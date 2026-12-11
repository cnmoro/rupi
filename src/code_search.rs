use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use model2vec_rs::model::StaticModel;
use ndarray::Array2;
use tree_sitter::{Language, Parser};

use crate::error::AgentError;

/// A single chunk of code from a file.
#[derive(Debug, Clone)]
pub struct CodeChunk {
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
    pub language: Option<String>,
}

/// A search result with score.
#[derive(Debug, Clone)]
pub struct CodeSearchResult {
    pub chunk: CodeChunk,
    /// How the two rankings agreed: 1.0 led both, 0.5 or less led only one.
    ///
    /// This orders the results and says nothing about how good the match is.
    /// Rank fusion throws the magnitudes away, which is what lets it combine a
    /// cosine with a BM25 weight at all.
    pub score: f32,
    /// How close the chunk is to the query, as the embedding model measures it.
    ///
    /// The calibrated half of the answer, and the number the ranking used to
    /// report. It is what tells a caller that a repository holds nothing about
    /// the question: every result in it scores low, where a fused score reads
    /// near 1.0 as soon as both rankings happen to agree on which chunk is least
    /// irrelevant. `None` when the model was unavailable and only keywords ran.
    pub similarity: Option<f32>,
}

/// Code search index built from a directory.
pub struct CodeSearchIndex {
    chunks: Vec<CodeChunk>,
    embeddings: Array2<f32>,
    boosts: Vec<f32>,
    lexical: Lexical,
}

static MODEL: Mutex<Option<StaticModel>> = Mutex::new(None);

fn get_model() -> Result<std::sync::MutexGuard<'static, Option<StaticModel>>, AgentError> {
    let mut guard = MODEL
        .lock()
        .map_err(|_| AgentError::Config("Model lock poisoned".into()))?;
    if guard.is_none() {
        *guard = Some(
            StaticModel::from_pretrained(
                "minishlab/potion-code-16M",
                None::<&str>,
                None,
                None::<&str>,
            )
            .map_err(|e| {
                AgentError::Config(format!(
                    "Failed to load code search model: {}. \
                         The model will be downloaded on first use from HuggingFace Hub.",
                    e
                ))
            })?,
        );
    }
    Ok(guard)
}

/// Known code file extensions and their language names.
fn language_for_ext(ext: &str) -> Option<&'static str> {
    match ext {
        "rs" => Some("rust"),
        "py" => Some("python"),
        "js" | "jsx" | "mjs" | "cjs" => Some("javascript"),
        "ts" | "tsx" | "mts" | "cts" => Some("typescript"),
        "go" => Some("go"),
        "java" => Some("java"),
        "rb" => Some("ruby"),
        "c" | "h" => Some("c"),
        "cpp" | "hpp" | "cc" | "cxx" | "C" => Some("cpp"),
        "cs" => Some("csharp"),
        "swift" => Some("swift"),
        "kt" | "kts" => Some("kotlin"),
        "scala" => Some("scala"),
        "php" => Some("php"),
        "r" | "R" => Some("r"),
        "m" => Some("matlab"),
        "lua" => Some("lua"),
        "sh" | "bash" | "zsh" => Some("shell"),
        "sql" => Some("sql"),
        "html" => Some("html"),
        "css" | "scss" | "less" => Some("css"),
        "toml" => Some("toml"),
        "yaml" | "yml" => Some("yaml"),
        "json" => Some("json"),
        "md" => Some("markdown"),
        "dockerfile" | "Dockerfile" => Some("dockerfile"),
        _ => None,
    }
}

/// Get a tree-sitter Language for a given language name.
/// Returns None for unsupported languages (falls back to line-based chunking).
fn tree_sitter_language(lang: &str, file_path: &str) -> Option<Language> {
    match lang {
        "rust" => Some(Language::new(tree_sitter_rust::LANGUAGE)),
        "python" => Some(Language::new(tree_sitter_python::LANGUAGE)),
        "javascript" => Some(Language::new(tree_sitter_javascript::LANGUAGE)),
        "typescript"
            if Path::new(file_path)
                .extension()
                .is_some_and(|ext| ext == "tsx") =>
        {
            Some(Language::new(tree_sitter_typescript::LANGUAGE_TSX))
        }
        "typescript" => Some(Language::new(tree_sitter_typescript::LANGUAGE_TYPESCRIPT)),
        "go" => Some(Language::new(tree_sitter_go::LANGUAGE)),
        "c" => Some(Language::new(tree_sitter_c::LANGUAGE)),
        "cpp" => Some(Language::new(tree_sitter_cpp::LANGUAGE)),
        "java" => Some(Language::new(tree_sitter_java::LANGUAGE)),
        "ruby" => Some(Language::new(tree_sitter_ruby::LANGUAGE)),
        "csharp" => Some(Language::new(tree_sitter_c_sharp::LANGUAGE)),
        _ => None,
    }
}

/// Standard file extensions for code files.
const CODE_EXTENSIONS: &[&str] = &[
    "rs", "py", "js", "jsx", "mjs", "cjs", "ts", "tsx", "mts", "cts", "go", "java", "rb", "c", "h",
    "cpp", "hpp", "cc", "cxx", "C", "cs", "swift", "kt", "kts", "scala", "php", "r", "R", "lua",
    "sh", "bash", "zsh", "sql",
];

/// Directories to always skip.
const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "build",
    "dist",
    ".next",
    "venv",
    ".venv",
    "__pycache__",
    ".cache",
    ".svelte-kit",
    ".nuxt",
    "out",
    ".idea",
    ".vscode",
    ".claude",
    "coverage",
    "vendor",
    ".gradle",
    ".tox",
    ".eggs",
    "egg-info",
    "site-packages",
    ".bzr",
    ".hg",
    ".svn",
    "CVS",
];

/// Target chunk length in source bytes.
const DESIRED_CHUNK_LENGTH: usize = 1500;

/// Walk files in a directory matching code extensions.
pub fn walk_code_files(path: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    walk_dir(path, &mut files);
    // Sorted, because the chunk order decides every tie in the ranking and
    // `read_dir` hands files back in whatever order the directory was written
    // in. Unsorted, the same tree ranked differently on two machines, and
    // differently again after a file was rewritten. `CachedRepository::refresh`
    // already sorted its own copy; this is the path `CodeSearchIndex::build`
    // and `index_path` take.
    files.sort();
    files
}

fn walk_dir(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().to_string();
        if file_name.starts_with('.') {
            continue;
        }
        if entry.file_type().map_or(true, |kind| kind.is_symlink()) {
            continue;
        }
        if path.is_dir() {
            if !SKIP_DIRS.contains(&file_name.as_str()) {
                walk_dir(&path, files);
            }
        } else if path.is_file() {
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                if CODE_EXTENSIONS.contains(&ext) {
                    files.push(path);
                }
            }
        }
    }
}

/// A chunk boundary (byte offsets into source).
#[derive(Debug, Clone)]
struct ChunkBoundary {
    start: usize,
    end: usize,
}

/// Deepest AST nesting this will descend into.
///
/// Recursion here follows the syntax tree, so nesting depth is attacker-chosen: a
/// 30 KB file of nested brackets drove it past the 2 MiB stack of the blocking
/// worker that runs `search_code`. A Rust stack overflow aborts the process — it is
/// not a catchable panic — so a file placed in any indexed repository could take
/// down the whole agent, every session in it, from a tool call that only reads code.
///
/// Past this depth the node is emitted whole rather than split. A chunk larger than
/// the target is a worse search result; a dead process is a worse outcome than that.
const MAX_AST_DEPTH: usize = 200;

/// Recursively merge child nodes up to desired_length.
/// Mirrors seemb's _merge_node_inner algorithm.
fn merge_node_inner(node: &tree_sitter::Node, desired_length: usize) -> Vec<ChunkBoundary> {
    merge_node_depth(node, desired_length, 0)
}

fn merge_node_depth(
    node: &tree_sitter::Node,
    desired_length: usize,
    depth: usize,
) -> Vec<ChunkBoundary> {
    if depth >= MAX_AST_DEPTH {
        return vec![ChunkBoundary {
            start: node.start_byte(),
            end: node.end_byte(),
        }];
    }
    if node.child_count() == 0 {
        return vec![ChunkBoundary {
            start: node.start_byte(),
            end: node.end_byte(),
        }];
    }

    let mut groups: Vec<ChunkBoundary> = Vec::new();
    let mut index = 0;
    let children: Vec<_> = (0..node.child_count())
        .filter_map(|i| node.child(i))
        .collect();

    while index < children.len() {
        let child = &children[index];
        let start = child.start_byte();
        let mut end = child.end_byte();
        index += 1;

        // If this single chunk is too large, recurse to split it
        if end - start > desired_length {
            groups.extend(merge_node_depth(child, desired_length, depth + 1));
            continue;
        }

        // Merge adjacent children while they fit
        while index < children.len() {
            let next = &children[index];
            if next.end_byte() - start > desired_length {
                break;
            }
            end = next.end_byte();
            index += 1;
        }

        groups.push(ChunkBoundary { start, end });
    }

    groups
}

/// Merge adjacent chunks up to desired_length, counting gaps in the source span.
fn merge_adjacent_chunks(chunks: &[ChunkBoundary], desired_length: usize) -> Vec<ChunkBoundary> {
    if chunks.is_empty() {
        return Vec::new();
    }

    let mut merged = Vec::new();
    let mut current_start = chunks[0].start;
    let mut current_end = chunks[0].end;

    for group in chunks.iter().skip(1) {
        if group.end - current_start > desired_length {
            merged.push(ChunkBoundary {
                start: current_start,
                end: current_end,
            });
            current_start = group.start;
            current_end = group.end;
        } else {
            current_end = group.end;
        }
    }

    merged.push(ChunkBoundary {
        start: current_start,
        end: current_end,
    });
    merged
}

/// AST-aware chunking using tree-sitter.
/// Mirrors seemb's chunk() function: parse, recursively merge nodes, return byte boundaries.
fn chunk_ast(source: &str, language: &Language, desired_length: usize) -> Vec<ChunkBoundary> {
    let stripped = source.trim();
    if stripped.is_empty() {
        return Vec::new();
    }

    let mut parser = Parser::new();
    parser.set_language(language).ok();
    let Some(tree) = parser.parse(source.as_bytes(), None) else {
        return Vec::new();
    };

    let root = tree.root_node();
    let raw_chunks = merge_node_inner(&root, desired_length);
    merge_adjacent_chunks(&raw_chunks, desired_length)
}

/// Line-based chunking fallback for unsupported languages.
/// Mirrors seemb's chunk_lines().
fn chunk_lines(source: &str, desired_length: usize) -> Vec<ChunkBoundary> {
    let stripped = source.trim();
    if stripped.is_empty() {
        return Vec::new();
    }

    let mut lines: Vec<ChunkBoundary> = Vec::new();
    let mut index = 0;
    for line in source.split('\n') {
        let line_len = line.len();
        lines.push(ChunkBoundary {
            start: index,
            end: index + line_len,
        });
        // +1 for the '\n' we split on
        index += line_len + 1;
    }

    merge_adjacent_chunks(&lines, desired_length)
}

/// The largest character boundary at or below `index`.
///
/// Every offset here comes from arithmetic — a line length, a tree-sitter node,
/// `end - 1` — and arithmetic does not respect characters. Slicing one byte
/// inside a `─` panics, which took the whole process down over a box-drawing
/// character in a source file. `str::floor_char_boundary` does this in the
/// standard library and is still unstable.
fn floor_char_boundary(source: &str, index: usize) -> usize {
    let mut index = index.min(source.len());
    while index > 0 && !source.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// Split a file's content into chunks using AST-aware or line-based chunking.
pub fn chunk_file(file_path: &str, content: &str, language: Option<String>) -> Vec<CodeChunk> {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // Try AST chunking if language is supported
    let boundaries = language
        .as_deref()
        .and_then(|lang| tree_sitter_language(lang, file_path))
        .map(|lang| chunk_ast(content, &lang, DESIRED_CHUNK_LENGTH))
        .unwrap_or_else(|| chunk_lines(content, DESIRED_CHUNK_LENGTH));

    if boundaries.is_empty() {
        return Vec::new();
    }

    // A newline belongs to the line it terminates. Count newlines strictly
    // before each offset, indexing them once instead of rescanning each prefix.
    let newlines: Vec<_> = content
        .match_indices('\n')
        .map(|(offset, _)| offset)
        .collect();
    let line_at = |offset| newlines.partition_point(|&newline| newline < offset) + 1;
    boundaries
        .into_iter()
        .filter_map(|b| {
            // Both ends land on characters, whatever the arithmetic produced.
            let end = floor_char_boundary(content, b.end);
            let start = floor_char_boundary(content, b.start).min(end);
            let text = &content[start..end];
            if text.trim().is_empty() {
                return None;
            }
            Some(CodeChunk {
                file_path: file_path.to_string(),
                start_line: line_at(start),
                end_line: line_at(end.saturating_sub(1).max(start)),
                content: text.to_string(),
                language: language.clone(),
            })
        })
        .collect()
}

/// Find all chunks in a directory.
pub fn index_path(path: &Path) -> Vec<CodeChunk> {
    let files = walk_code_files(path);
    let mut all_chunks = Vec::new();
    for file_path in &files {
        if std::fs::metadata(file_path).map_or(true, |m| m.len() > MAX_INDEXED_FILE_BYTES) {
            continue;
        }
        let Some(content) = std::fs::File::open(file_path)
            .ok()
            .and_then(read_indexable_source)
        else {
            continue;
        };
        let rel = file_path
            .strip_prefix(path)
            .unwrap_or(file_path)
            .to_string_lossy()
            .to_string();
        let ext = file_path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let language = language_for_ext(ext).map(|s| s.to_string());
        let chunks = chunk_file(&rel, &content, language);
        all_chunks.extend(chunks);
    }
    all_chunks
}

fn read_indexable_source(reader: impl Read) -> Option<String> {
    // Metadata can be stale by the time the file is read. One extra byte
    // distinguishes a file at the limit from an oversized one.
    let mut content = String::new();
    reader
        .take(MAX_INDEXED_FILE_BYTES + 1)
        .read_to_string(&mut content)
        .ok()?;
    (content.len() as u64 <= MAX_INDEXED_FILE_BYTES).then_some(content)
}

#[derive(Debug, PartialEq, Eq)]
/// Identity of a file revision, used to decide whether its chunks can be reused.
///
/// Modification time and length alone are not enough. A checkout, `tar -x`,
/// `rsync -a`, and `cp -p` all restore the recorded mtime, and coarse-granularity
/// filesystems collide on it anyway — so two different revisions of the same size
/// compared equal, and search then served content that no longer existed while
/// missing what did.
///
/// Status change time closes that. Unlike mtime it is set by the kernel on every
/// write and cannot be restored by the tools above. The inode catches a file
/// replaced wholesale. Both come from the same `metadata` call, so this costs no
/// extra I/O — which matters, because the whole point of the stamp is to avoid
/// reading the file.
///
/// Residual: an edit that lands inside the filesystem's own timestamp granularity
/// still looks unchanged. Catching that needs the content itself, which is the
/// read this exists to avoid; git handles the same case with its racy-timestamp
/// rule. The realistic cases — a checkout, `rsync -a`, `cp -p`, `tar -x` — all
/// happen far outside that window and are caught.
struct FileStamp {
    modified: Option<std::time::SystemTime>,
    len: u64,
    /// Seconds and nanoseconds of the last status change, on unix.
    changed: Option<(i64, i64)>,
    /// Inode, on unix.
    inode: Option<u64>,
}

/// Read the unix-only parts of a stamp.
#[cfg(unix)]
fn unix_identity(metadata: &std::fs::Metadata) -> (Option<(i64, i64)>, Option<u64>) {
    use std::os::unix::fs::MetadataExt;
    (
        Some((metadata.ctime(), metadata.ctime_nsec())),
        Some(metadata.ino()),
    )
}

/// Off unix there is no status change time, so only the creation time is used.
///
/// That identifies a file replaced by a new one, which is what most editors and
/// archive tools do. It does not identify a same-size edit made in place with the
/// modification time restored afterwards, so that case stays undetected on Windows.
/// The content digest cannot help: it prevents needless re-embedding once a read
/// happens, and here no read is prompted.
#[cfg(not(unix))]
fn unix_identity(metadata: &std::fs::Metadata) -> (Option<(i64, i64)>, Option<u64>) {
    // `created` rather than a platform-specific accessor: it is stable everywhere
    // and needs no per-target API I cannot compile here to verify.
    let created = metadata
        .created()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|since| (since.as_secs() as i64, since.subsec_nanos() as i64));
    (created, None)
}

struct CachedFile {
    stamp: FileStamp,
    /// Digest of the content these chunks were built from.
    ///
    /// The stamp decides whether to LOOK at a file; this decides whether to
    /// re-embed it. Status change time moves on `chmod`, `chown`, `touch`, and on
    /// every file of a tree restored by `rsync -a` or `tar -x` — none of which
    /// alter a byte. Without this, each of those forced a full re-embed of the
    /// whole repository, which is a worse problem than the stale results the
    /// stricter stamp was added to prevent.
    content_hash: String,
    chunks: Vec<CodeChunk>,
    embeddings: Vec<Vec<f32>>,
    /// One entry per chunk, in the same order.
    terms: Vec<ChunkTerms>,
}

/// Digest of a file's content, used to decide whether embeddings can be kept.
fn content_digest(content: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    format!("{:x}", hasher.finalize())
}

#[derive(Default)]
struct CachedRepository {
    files: BTreeMap<PathBuf, CachedFile>,
    index: Option<Arc<CodeSearchIndex>>,
    /// Whether the term counts were dropped because the corpus passed
    /// [`MAX_LEXICAL_BYTES`]. They have to be rebuilt before the lexical half
    /// can be used again, and the stamp check will not do it.
    terms_dropped: bool,
}

/// One repository's cache, with its own lock.
///
/// The whole map used to sit behind a single mutex held for the entire refresh —
/// the directory walk, every file read, and the embedding call. A search of a
/// small repository then waited on an unrelated large one being indexed, which
/// matters because several sessions share this process. The map lock is now held
/// only long enough to find the slot.
struct CacheSlot {
    /// When this repository was last searched, for eviction order. Read while
    /// holding the map lock, so it lives outside the per-repository mutex.
    last_used: std::sync::atomic::AtomicU64,
    repo: Mutex<CachedRepository>,
}

impl Default for CacheSlot {
    fn default() -> Self {
        CacheSlot {
            last_used: std::sync::atomic::AtomicU64::new(0),
            repo: Mutex::new(CachedRepository::default()),
        }
    }
}

/// Ticks once per search, so the cache can order its entries by recency.
static CACHE_CLOCK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl CachedRepository {
    fn refresh(
        &mut self,
        root: &Path,
        mut encode: impl FnMut(&[String]) -> Result<Vec<Vec<f32>>, AgentError>,
    ) -> Result<Arc<CodeSearchIndex>, AgentError> {
        let mut paths = walk_code_files(root);
        paths.sort();
        // Decided before anything is counted, because the decision is whether to
        // count at all. One extra `metadata` call per file, against a rebuild
        // this bounds to about 50 ms: see `MAX_LEXICAL_BYTES`.
        let source_bytes: u64 = paths
            .iter()
            .filter_map(|path| std::fs::metadata(path).ok())
            .map(|data| data.len())
            // Only the files that will actually be read. One generated 9 MiB
            // file in a code extension is skipped by the size limit below and
            // indexed as nothing, and counting it switched the keyword half off
            // for a repository of thirty-eight bytes.
            .filter(|bytes| *bytes <= MAX_INDEXED_FILE_BYTES)
            .sum();
        let lexical_wanted = source_bytes <= MAX_LEXICAL_BYTES;
        // A corpus that passed the cap and came back under it. Every file whose
        // stamp still matches is skipped below without being looked at, so the
        // counts dropped back then would never be rebuilt: the merge would see
        // terms for the one file that happened to change and nothing for the
        // rest, and its postings would number chunks that belong to other files.
        // The chunks are still cached, so this needs no file read.
        if lexical_wanted && self.terms_dropped {
            for file in self.files.values_mut() {
                file.terms = file
                    .chunks
                    .iter()
                    .map(|chunk| chunk_terms(&chunk.content))
                    .collect();
            }
            self.terms_dropped = false;
            self.index = None;
        }
        let mut changed = false;
        let old_len = self.files.len();
        self.files
            .retain(|path, _| paths.binary_search(path).is_ok());
        changed |= old_len != self.files.len();
        if changed {
            self.index = None;
        }
        for path in paths {
            let metadata = std::fs::metadata(&path)?;
            let (status_changed, inode) = unix_identity(&metadata);
            let stamp = FileStamp {
                modified: metadata.modified().ok(),
                len: metadata.len(),
                changed: status_changed,
                inode,
            };
            // On unix the stamp carries a status change time, which moves on every
            // write, so a matching stamp is trustworthy and costs no read.
            //
            // Off unix there is no such field: a same-size edit made in place with
            // the modification time restored compares equal, which is the bug this
            // whole stamp exists to prevent. There the content is read and digested
            // instead, bounded by the same size limit the indexer already applies —
            // a read per file is far cheaper than serving results for code that is
            // no longer on disk.
            let stamp_matches = self
                .files
                .get(&path)
                .is_some_and(|file| file.stamp == stamp);
            if stamp_matches && cfg!(unix) {
                continue;
            }
            let content = if stamp.len > MAX_INDEXED_FILE_BYTES {
                String::new()
            } else {
                std::fs::File::open(&path)
                    .ok()
                    .and_then(read_indexable_source)
                    .unwrap_or_default()
            };
            let content_hash = content_digest(&content);

            // The stamp changed but the bytes did not: keep the work. This is the
            // ordinary outcome of a permission change or a tree restore, and
            // re-embedding there costs the whole repository for nothing.
            if let Some(existing) = self.files.get_mut(&path) {
                if existing.content_hash == content_hash {
                    existing.stamp = stamp;
                    continue;
                }
            }

            let chunks = if content.is_empty() {
                Vec::new()
            } else {
                let relative = path.strip_prefix(root).unwrap_or(&path).to_string_lossy();
                let language = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .and_then(language_for_ext)
                    .map(str::to_owned);
                chunk_file(&relative, &content, language)
            };
            let texts: Vec<_> = chunks.iter().map(|chunk| chunk.content.clone()).collect();
            let embeddings = if texts.is_empty() {
                Vec::new()
            } else {
                encode(&texts)?
            };
            if embeddings.len() != chunks.len() {
                return Err(AgentError::Config(
                    "Embedding count does not match chunks".into(),
                ));
            }
            let terms: Vec<ChunkTerms> = if lexical_wanted {
                chunks
                    .iter()
                    .map(|chunk| chunk_terms(&chunk.content))
                    .collect()
            } else {
                // Recorded here rather than where the rest are dropped, because
                // this function can return early — a file deleted between the
                // walk and the stat, or an embedding call that fails — and then
                // the drop below never runs. A cache left holding counts for
                // some files and not others is the one state that makes a
                // posting point at another file's chunk.
                self.terms_dropped = true;
                Vec::new()
            };
            self.index = None;
            self.files.insert(
                path,
                CachedFile {
                    stamp,
                    content_hash,
                    chunks,
                    embeddings,
                    terms,
                },
            );
            changed = true;
        }
        if changed || self.index.is_none() {
            let chunks: Vec<_> = self
                .files
                .values()
                .flat_map(|file| file.chunks.clone())
                .collect();
            let rows: Vec<_> = self
                .files
                .values()
                .flat_map(|file| file.embeddings.iter())
                .collect();
            let dim = rows.first().map_or(0, |row| row.len());
            let embeddings = Array2::from_shape_vec(
                (rows.len(), dim),
                rows.into_iter().flatten().copied().collect(),
            )
            .map_err(|e| AgentError::Config(format!("Invalid embedding matrix: {e}")))?;
            let boosts = chunks.iter().map(ranking_boost).collect();
            // Merged from the cache in the same file order the chunks came from,
            // which is what `Lexical::merge` requires.
            let lexical = if lexical_wanted {
                Lexical::merge(self.files.values().flat_map(|file| file.terms.iter()))
            } else {
                // A repository that grew past the cap still holds the counts of
                // every file cached while it was under it. Dropped here, both to
                // free them and so the merge above can never be fed a partial
                // corpus, which would point its postings at the wrong chunks.
                for file in self.files.values_mut() {
                    file.terms = Vec::new();
                    file.terms.shrink_to_fit();
                }
                self.terms_dropped = true;
                Lexical::none()
            };
            // The posting lists hold indices into `chunks`, and a result built
            // from a wrong index names the wrong file with nothing in the score
            // to show it. What makes that impossible is structural, not checked:
            // `terms` is only ever built beside the chunks it counts, in the one
            // place that constructs a `CachedFile`, and this line and the line
            // above walk the same map in the same order. A tripwire on the count
            // is all that is left to check, and it is O(1).
            //
            // Comparing the posting lists themselves would catch a reordering
            // too, but it has to rebuild them from the chunk text to do it —
            // exactly the work the per-file cache exists to avoid — and that made
            // every refresh in a debug build four to six times slower, which is
            // the build `cargo test` and `cargo run` use.
            // Checked, not asserted. A debug assertion here only turns a wrong
            // answer into a panic for developers and leaves it wrong for
            // everyone else, and the failure is silent by nature: the postings
            // would number chunks that belong to other files, and name them in
            // results with nothing in the score to show it. Half a ranking is an
            // acceptable degradation; a confident wrong file is not.
            let lexical = if lexical.lengths.is_empty() || lexical.lengths.len() == chunks.len() {
                lexical
            } else {
                self.terms_dropped = true;
                eprintln!(
                    "rupi: the code search keyword index did not line up with the chunks \
                     — ranking on embeddings alone until the next change"
                );
                Lexical::none()
            };
            self.index = Some(Arc::new(CodeSearchIndex {
                chunks,
                embeddings,
                boosts,
                lexical,
            }));
        }
        Ok(self.index.as_ref().expect("index initialized").clone())
    }
}

/// A bounded cache keyed by canonical repository path. Unchanged files keep
/// their chunks and embeddings; edits, additions, and deletions refresh the index.
pub fn cached_index(path: &Path) -> Result<Arc<CodeSearchIndex>, AgentError> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<CacheSlot>>>> = OnceLock::new();
    let root = path.canonicalize()?;

    // Hold the map lock only to find the slot, then release it before any I/O or
    // embedding work, so an unrelated repository is never blocked behind this one.
    let slot = {
        let mut cache = CACHE
            .get_or_init(Default::default)
            .lock()
            .map_err(|_| AgentError::Config("Search cache lock poisoned".into()))?;
        if cache.len() >= 4 && !cache.contains_key(&root) {
            // Evict the least recently used, not whichever bucket the hasher
            // happens to yield first. Dropping the repository that was just
            // searched sends the next query back into a full re-embed of it.
            let victim = cache
                .iter()
                .min_by_key(|(_, slot)| slot.last_used.load(std::sync::atomic::Ordering::Relaxed))
                .map(|(key, _)| key.clone());
            if let Some(key) = victim {
                cache.remove(&key);
            }
        }
        let slot = cache.entry(root.clone()).or_default().clone();
        slot.last_used.store(
            CACHE_CLOCK.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            std::sync::atomic::Ordering::Relaxed,
        );
        slot
    };

    let mut repo = slot
        .repo
        .lock()
        .map_err(|_| AgentError::Config("Search cache lock poisoned".into()))?;
    repo.refresh(&root, |texts| {
        let guard = get_model()?;
        let model = guard
            .as_ref()
            .ok_or_else(|| AgentError::Config("Model not loaded".into()))?;
        Ok(model.encode(texts))
    })
}

fn ranking_boost(chunk: &CodeChunk) -> f32 {
    let has_def = chunk.content.lines().any(|line| {
        let line = line.trim();
        [
            "fn ",
            "def ",
            "class ",
            "struct ",
            "impl ",
            "trait ",
            "enum ",
            "type ",
            "interface ",
            "function ",
            "public ",
            "async ",
            "pub ",
        ]
        .iter()
        .any(|prefix| line.starts_with(prefix))
    });
    let mut boost = if has_def { 1.15 } else { 1.0 };
    let path = Path::new(&chunk.file_path);
    let mut directories = path.parent().into_iter().flat_map(Path::iter);
    let test_file = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .is_some_and(|stem| {
            matches!(stem, "test" | "tests") || stem.starts_with("test_") || stem.ends_with("_test")
        });
    if test_file
        || directories
            .clone()
            .any(|name| name == "test" || name == "tests")
    {
        boost *= 0.85;
    }
    if directories.any(|name| name == "example" || name == "examples") {
        boost *= 0.9;
    }
    boost
}

fn select_top_k(scored: &mut Vec<(usize, f32)>, k: usize) {
    let compare = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if k < scored.len() {
        scored.select_nth_unstable_by(k, compare);
        scored.truncate(k);
    }
    scored.sort_by(compare);
}

/// The lexical half of the index: BM25 posting lists over the same chunks.
///
/// A static embedding has no interaction between the query and the document.
/// `potion-code-16M` averages token vectors, so a query's rare decisive word
/// carries no more weight than its common ones, and the chunk that holds only
/// that word loses to a chunk that reads like the query in general. BM25 weights
/// a term by how rare it is and by how often the chunk repeats it. The two
/// rankings fail on different queries, which is the whole reason to fuse them.
struct Lexical {
    /// Each term, and every chunk that holds it with the count in that chunk.
    postings: HashMap<String, Vec<(u32, u32)>>,
    /// Term count of every chunk, indexed as `chunks` is.
    lengths: Vec<u32>,
    /// Mean of `lengths`, never zero, so length normalization stays defined.
    average_length: f32,
}

/// The largest file the indexer reads. Anything bigger is indexed as nothing.
const MAX_INDEXED_FILE_BYTES: u64 = 1_000_000;

/// How strong the best keyword match must be for the lexical half to vote.
///
/// Inverse document frequency already weights a common term down, but the
/// fusion never sees a weight: it sees a rank, and a term in nine chunks out of
/// ten still ranks some chunk first. A question about graphics code, asked of a
/// repository that has none, ranked first on the strength of the word "with".
///
/// One matching term of average length scores about its own weight, so this is
/// a floor on that weight: 1.0 is a term in about a third of the chunks or
/// fewer. Below it the lexical ranking is not evidence of anything and the dense
/// ranking stands alone. The floor is absolute rather than a share of the
/// corpus, which is what keeps it meaningful in a repository of ten chunks,
/// where every term is in most of them and no share can tell them apart.
///
/// It gates the fusion only. [`search_keyword`] ranks whatever it has, because
/// when the model is missing there is no other half to fall back to.
const MIN_LEXICAL_EVIDENCE: f32 = 1.0;

/// Where BM25 stops rewarding one more occurrence of a term.
const BM25_K1: f32 = 1.2;
/// How much BM25 discounts a long chunk.
const BM25_B: f32 = 0.75;

/// The most indexable source the lexical half is built for, in bytes.
///
/// Above this the index keeps the dense ranking alone, which is what rupi did
/// before the lexical half existed. The point is a bound, not a guess: measured
/// over subtrees of a kernel checkout, the lexical half costs about 6 MB of
/// resident memory and about 6 ms of post-edit rebuild per MB of source, so at
/// this cap it can never cost more than roughly 50 MB and 50 ms, whatever the
/// repository. Without a cap, 145 MB of source cost 811 MB and 1.6 s, and the
/// cache holds four repositories at once.
///
/// A cold index of that much source already takes a minute, so the size where
/// the fusion is switched off is a size where this tool was the wrong one
/// anyway. 8 MiB covers rupi itself about ten times over.
const MAX_LEXICAL_BYTES: u64 = 8 * 1024 * 1024;

/// The weight of a term `holders` of `documents` chunks hold.
///
/// The `+ 1.0` inside the logarithm is what keeps the weight positive for a term
/// most chunks hold. Without it a term in over half the corpus scores negative
/// and pushes its own matches down the ranking.
fn term_weight(documents: usize, holders: usize) -> f32 {
    let holders = holders as f32;
    ((documents as f32 - holders + 0.5) / (holders + 0.5) + 1.0).ln()
}

/// What one term adds to one chunk's BM25 score.
fn bm25(weight: f32, count: u32, length: u32, average_length: f32) -> f32 {
    let count = count as f32;
    weight * (count * (BM25_K1 + 1.0))
        / (count + BM25_K1 * (1.0 - BM25_B + BM25_B * length as f32 / average_length))
}
/// The constant of reciprocal rank fusion, at its usual value.
///
/// It sets how fast the reward falls with rank. At 60 the first result is worth
/// 1/61 and the tenth 1/70, so a chunk both rankings like beats one that leads a
/// single ranking, which is exactly the judgement being asked for.
const RRF_K: f32 = 60.0;

/// How much the lexical ranking counts against the dense one.
///
/// One each, and deliberately not tuned finer: the two query families in the
/// tests do not agree about which way to lean, and neither is good enough
/// evidence to overrule the other. See `fusing_beats_the_embedding_ranking`,
/// which prints the whole sweep.
const LEXICAL_WEIGHT: f32 = 1.0;

/// Reciprocal rank fusion of two rankings, each ordered best first.
///
/// Scaled by the best score possible, so 1.0 led both rankings and a lone first
/// place is its own weight's share of that.
///
/// Equal weights make exact ties ordinary rather than rare: rank 1 in one
/// ranking and rank 2 in the other scores bit-identically either way round, and
/// over this crate's own doc-comment queries about one query in twenty has its
/// first result settled that way. `select_top_k` then decides by chunk index,
/// which is the sorted path order, so the tie goes to the file that sorts first.
/// That is arbitrary with respect to relevance, and it is the reason
/// `walk_code_files` sorts: arbitrary and reproducible beats arbitrary and not.
/// Breaking those ties by the dense score instead was measured, and ranked no
/// better, so the simpler rule stays.
fn fuse(
    dense: &[(usize, f32)],
    lexical: &[(usize, f32)],
    lexical_weight: f32,
) -> Vec<(usize, f32)> {
    let best = (1.0 + lexical_weight) / (RRF_K + 1.0);
    let mut fused: HashMap<usize, f32> = HashMap::new();
    for (ranking, weight) in [(dense, 1.0), (lexical, lexical_weight)] {
        for (rank, (index, _)) in ranking.iter().enumerate() {
            *fused.entry(*index).or_default() += weight / (RRF_K + rank as f32 + 1.0);
        }
    }
    fused
        .into_iter()
        .map(|(index, score)| (index, score / best))
        .collect()
}

/// Say once that search is running on keywords alone.
///
/// The index already exists by then, so results keep arriving and the output
/// looks ordinary. Half the ranking is missing and nothing else would say so.
fn warn_once_that_the_model_is_missing() {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("rupi: the code search model is unavailable — ranking on keywords alone");
    }
}

/// How many candidates each ranking offers the fusion.
///
/// Wide enough that a chunk one ranking buried is still there for the other to
/// rescue; narrow enough that rank 300 cannot outweigh rank 2.
fn fusion_pool(top_k: usize, chunks: usize) -> usize {
    // Saturating, because `search` is public and `top_k` is the caller's. The
    // tool clamps it to 50, but a plain multiplication here would panic on a
    // debug build for any caller that did not.
    top_k.saturating_mul(10).max(50).min(chunks)
}

/// The terms of one text, as BM25 counts them.
///
/// Identifiers are indexed whole AND in parts. `tokenize` keeps `_`, so
/// `locate_boundary` is a single token and the query "locate boundary" matched
/// none of it. The whole token stays because an exact identifier must still
/// outrank a chunk that merely mentions both words apart.
fn lexical_terms(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if raw.len() < 2 {
            continue;
        }
        let whole = raw.to_lowercase();
        let parts = split_identifier(raw);
        // Added when they say something the whole token does not. Asking only
        // whether there is more than one part threw away the single surviving
        // word of `x_coordinate`, `BM25_B`, `O_NOFOLLOW` and every `_name`-style
        // binding, because the single-letter pieces had already been dropped. The
        // identifier was then indexed whole and nothing else, which is the case
        // the splitting exists for.
        let says_more = match parts.as_slice() {
            [] => false,
            [only] => *only != whole,
            _ => true,
        };
        terms.push(whole);
        if says_more {
            terms.extend(parts);
        }
    }
    terms
}

/// The words inside an identifier, including acronym runs such as `HTTPServer`.
fn split_identifier(identifier: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    for piece in identifier.split('_') {
        let mut start = 0usize;
        let mut previous_lower = false;
        let mut previous_upper = false;
        let mut characters = piece.char_indices().peekable();
        while let Some((at, character)) = characters.next() {
            let uppercase = character.is_uppercase();
            // In HTTPServer, S ends the uppercase run and begins the next word.
            let starts_word_after_acronym = previous_upper
                && characters
                    .peek()
                    .is_some_and(|(_, next)| next.is_lowercase());
            if uppercase && (previous_lower || starts_word_after_acronym) {
                parts.push(piece[start..at].to_lowercase());
                start = at;
            }
            previous_lower = character.is_lowercase() || character.is_numeric();
            previous_upper = uppercase;
        }
        if start < piece.len() {
            parts.push(piece[start..].to_lowercase());
        }
    }
    parts.retain(|part| part.len() >= 2);
    parts
}

/// How often each term occurs in one chunk, sorted by term.
///
/// Kept per file in the index cache, beside that file's embeddings and for the
/// same reason: a changed file rebuilds the whole index, and re-tokenizing every
/// other file for that was three quarters of the rebuild.
///
/// It costs about two and a half times the chunk text it indexes, measured over
/// this crate's own `src`, and the posting lists add about as much again. That is
/// per repository, and the cache holds four. A term is stored once per chunk that
/// holds it; interning them against one table per repository would recover most
/// of it, at the price of a vocabulary that has to survive every refresh, and
/// [`MAX_LEXICAL_BYTES`] bounds the whole thing instead.
type ChunkTerms = Vec<(String, u32)>;

/// Count the terms of one chunk.
fn chunk_terms(content: &str) -> ChunkTerms {
    let mut counts: HashMap<String, u32> = HashMap::new();
    for term in lexical_terms(content) {
        *counts.entry(term).or_default() += 1;
    }
    let mut terms: ChunkTerms = counts.into_iter().collect();
    // Sorted so the posting lists come out the same whatever the hasher did.
    terms.sort();
    terms
}

impl Lexical {
    /// No lexical half at all: every query abstains and the dense ranking stands.
    fn none() -> Self {
        Lexical {
            postings: HashMap::new(),
            lengths: Vec::new(),
            average_length: 1.0,
        }
    }

    fn build(chunks: &[CodeChunk]) -> Self {
        let counted: Vec<ChunkTerms> = chunks
            .iter()
            .map(|chunk| chunk_terms(&chunk.content))
            .collect();
        Lexical::merge(counted.iter())
    }

    /// Posting lists over chunks already counted, in the order given.
    ///
    /// The order is the caller's invariant: it must match the order of the
    /// `chunks` the same index holds, or a result points at another chunk.
    fn merge<'a>(counted: impl Iterator<Item = &'a ChunkTerms>) -> Self {
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut lengths: Vec<u32> = Vec::new();
        let mut total = 0u64;
        for (index, terms) in counted.enumerate() {
            let length: u64 = terms.iter().map(|(_, count)| u64::from(*count)).sum();
            lengths.push(length.min(u64::from(u32::MAX)) as u32);
            total += length;
            for (term, count) in terms {
                // Looked up before cloning: the term is already in the map for
                // every chunk after the first that holds it, and cloning the key
                // on each of those was most of the merge.
                match postings.get_mut(term.as_str()) {
                    Some(list) => list.push((index as u32, *count)),
                    None => {
                        postings.insert(term.clone(), vec![(index as u32, *count)]);
                    }
                }
            }
        }
        let average_length = if total == 0 || lengths.is_empty() {
            1.0
        } else {
            total as f32 / lengths.len() as f32
        };
        Lexical {
            postings,
            lengths,
            average_length,
        }
    }

    /// BM25 for every chunk a query term reaches, boosted as the dense half is.
    ///
    /// Empty when no term is in the index: a query of stop words scores nothing,
    /// and scoring nothing must not be mistaken for scoring every chunk zero.
    fn score(&self, query: &str, boosts: &[f32]) -> Vec<(usize, f32)> {
        let documents = self.lengths.len();
        if documents == 0 {
            return Vec::new();
        }
        let mut terms = lexical_terms(query);
        terms.sort();
        terms.dedup();
        let mut accumulated = vec![0f32; documents];
        let mut reached = false;
        for term in terms {
            let Some(postings) = self.postings.get(&term) else {
                continue;
            };
            let weight = term_weight(documents, postings.len());
            reached = true;
            for &(document, count) in postings {
                let index = document as usize;
                accumulated[index] += bm25(weight, count, self.lengths[index], self.average_length);
            }
        }
        if !reached {
            return Vec::new();
        }
        accumulated
            .into_iter()
            .enumerate()
            .filter(|(_, score)| *score > 0.0)
            .map(|(index, score)| (index, score * boosts.get(index).copied().unwrap_or(1.0)))
            .collect()
    }
}

impl CodeSearchIndex {
    /// Build an index from a directory.
    pub fn build(path: &Path) -> Result<Self, AgentError> {
        let guard = get_model()?;
        let model = guard
            .as_ref()
            .ok_or_else(|| AgentError::Config("Model not loaded".into()))?;
        let chunks = index_path(path);
        if chunks.is_empty() {
            return Err(AgentError::Config("No code files found to index".into()));
        }

        // Embed all chunks
        let texts: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
        let raw = model.encode(&texts);
        let n = raw.len();
        let dim = if n == 0 { 0 } else { raw[0].len() };
        let flat: Vec<f32> = raw.into_iter().flatten().collect();
        let embeddings = if n > 0 && dim > 0 {
            Array2::from_shape_vec((n, dim), flat).map_err(|e| {
                AgentError::Config(format!("Failed to build embedding matrix: {}", e))
            })?
        } else {
            Array2::from_shape_vec((0, 0), vec![])
                .map_err(|e| AgentError::Config(format!("Empty index: {}", e)))?
        };

        let boosts = chunks.iter().map(ranking_boost).collect();
        // The same cap as `CachedRepository::refresh`, measured on the chunk text
        // rather than on the files, because by here the files are already read.
        let indexed_bytes: u64 = chunks.iter().map(|chunk| chunk.content.len() as u64).sum();
        let lexical = if indexed_bytes <= MAX_LEXICAL_BYTES {
            Lexical::build(&chunks)
        } else {
            Lexical::none()
        };
        Ok(CodeSearchIndex {
            chunks,
            embeddings,
            boosts,
            lexical,
        })
    }

    /// Search with a natural language query.
    ///
    /// Two rankings are fused: the dense one over `potion-code-16M` embeddings
    /// and the BM25 one from [`Lexical`]. Reciprocal rank fusion needs no shared
    /// scale between them, which matters because a cosine and a BM25 weight have
    /// none, and no scale a corpus does not set.
    ///
    /// Each result carries both numbers, because they answer different
    /// questions: `score` is how the two rankings agreed and orders the list,
    /// and `similarity` is how close the chunk is, which is the only one of the
    /// two that can say a repository holds nothing about the query.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<CodeSearchResult> {
        if self.chunks.is_empty() || query.trim().is_empty() || top_k == 0 {
            return Vec::new();
        }
        let pool = fusion_pool(top_k, self.chunks.len());
        // Filled by chunk index, in order, before the ranking is cut down, so a
        // result the lexical half alone brought in still reports its own cosine.
        let mut cosines: Vec<f32> = Vec::new();
        let mut dense = self.dense_scores(query, &mut cosines);
        let similarity = (!dense.is_empty()).then_some(cosines);
        select_top_k(&mut dense, pool);
        let mut lexical = self.lexical.score(query, &self.boosts);
        select_top_k(&mut lexical, pool);
        // A ranking whose best match is weak is not evidence, and rank fusion
        // cannot express how weak it is: see `MIN_LEXICAL_EVIDENCE`.
        if lexical
            .first()
            .is_none_or(|(_, best)| *best < MIN_LEXICAL_EVIDENCE)
        {
            lexical.clear();
        }

        // Fused even when one half came back empty, which is not an error: a
        // query of stop words reaches no indexed term, and the model is loaded
        // lazily so it can fail after the index already exists. One path keeps
        // one meaning for the score, and the lone ranking is still an answer.
        let mut scored = fuse(&dense, &lexical, LEXICAL_WEIGHT);
        // The map hands them over in an arbitrary order, and `select_top_k`
        // breaks ties by chunk index, so the result is the same every run.
        select_top_k(&mut scored, top_k);
        self.results(&scored, top_k, similarity.as_deref())
    }

    /// Cosine similarity against every chunk, boosted, and the plain cosines.
    ///
    /// Two numbers because they are for different things. The boosted score
    /// ranks; the plain cosine is what a caller reads as "how close is this",
    /// and reporting the boosted one put a definition in a non-test file at
    /// 1.149 under a legend that promised zero to one.
    fn dense_scores(&self, query: &str, cosines: &mut Vec<f32>) -> Vec<(usize, f32)> {
        let Ok(guard) = get_model() else {
            warn_once_that_the_model_is_missing();
            return Vec::new();
        };
        let Some(model) = guard.as_ref() else {
            warn_once_that_the_model_is_missing();
            return Vec::new();
        };
        let query_emb = model.encode_single(query);
        let dim = self.embeddings.ncols();
        if dim == 0 || query_emb.len() != dim {
            return Vec::new();
        }
        cosines.clear();
        cosines.reserve(self.embeddings.nrows());
        (0..self.embeddings.nrows())
            .map(|i| {
                // Embeddings and the query are already L2-normalized by model2vec.
                let dot: f32 = self
                    .embeddings
                    .row(i)
                    .iter()
                    .zip(query_emb.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                cosines.push(dot);
                (i, dot * self.boosts[i])
            })
            .collect()
    }

    /// The first `top_k` of an already ordered ranking, as results.
    fn results(
        &self,
        scored: &[(usize, f32)],
        top_k: usize,
        similarity: Option<&[f32]>,
    ) -> Vec<CodeSearchResult> {
        scored
            .iter()
            .take(top_k)
            .map(|&(index, score)| CodeSearchResult {
                chunk: self.chunks[index].clone(),
                score,
                similarity: similarity.map(|all| all[index]),
            })
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Total number of indexed chunks.
    pub fn len(&self) -> usize {
        self.chunks.len()
    }
}

/// Format search results for display.
pub fn format_results(query: &str, results: &[CodeSearchResult]) -> String {
    const PREVIEW_LINES: usize = 5;
    const PREVIEW_LINE_BYTES: usize = 2000;

    if results.is_empty() {
        return format!("No results found for: {}\n", query);
    }

    let mut out = format!("Search results for: {}\n", query);
    if results.iter().any(|r| r.similarity.is_some()) {
        // Named, because two numbers with no legend is worse than one.
        out.push_str(
            "score: how the keyword and embedding rankings agreed. \
             similarity: how close the chunk is, 0 to 1 — low for every result \
             means the code is not here.\n",
        );
    }
    out.push('\n');
    for (i, r) in results.iter().enumerate() {
        match r.similarity {
            Some(similarity) => out.push_str(&format!(
                "{}. {}:{}-{} (score: {:.4}, similarity: {:.4})\n",
                i + 1,
                r.chunk.file_path,
                r.chunk.start_line,
                r.chunk.end_line,
                r.score,
                similarity
            )),
            None => out.push_str(&format!(
                "{}. {}:{}-{} (score: {:.4})\n",
                i + 1,
                r.chunk.file_path,
                r.chunk.start_line,
                r.chunk.end_line,
                r.score
            )),
        }
        let mut lines = r.chunk.content.lines();
        for line in lines.by_ref().take(PREVIEW_LINES) {
            let end = floor_char_boundary(line, PREVIEW_LINE_BYTES);
            out.push_str("  ");
            out.push_str(&line[..end]);
            if end < line.len() {
                out.push('…');
            }
            out.push('\n');
        }
        if lines.next().is_some() {
            out.push_str("  ...\n");
        }
        out.push('\n');
    }
    out
}

/// Split a string into plain tokens: lowercase, at least two characters, `_` kept.
///
/// Public since before the lexical index, which uses `lexical_terms` instead
/// because that also splits identifiers apart. Nothing inside the crate calls
/// this one now.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| s.len() >= 2)
        .map(|s| s.to_lowercase())
        .collect()
}

/// Keyword-only search, for when the embedding model is unavailable.
///
/// The same BM25 the index fuses, scored in one pass and counting only the
/// query's own terms. Building the whole inverted index for one call instead
/// took four times as long and held the corpus twice over — 273 MB for a 45 MB
/// tree — and this is the path taken when the machine could not even load a
/// 16 MB model, so it is the last place to spend memory.
///
/// Before that it was a second, weaker scorer with no inverse document
/// frequency at all, which ranked a chunk repeating `the` above one holding the
/// rare term that was asked for.
pub fn search_keyword(chunks: &[CodeChunk], query: &str, top_k: usize) -> Vec<CodeSearchResult> {
    if chunks.is_empty() || query.trim().is_empty() || top_k == 0 {
        return Vec::new();
    }
    let mut wanted = lexical_terms(query);
    wanted.sort();
    wanted.dedup();
    if wanted.is_empty() {
        return Vec::new();
    }

    // One pass: the length of every chunk, and the count of every query term in
    // the chunks that hold one. Nothing else is kept.
    let mut lengths: Vec<u32> = Vec::with_capacity(chunks.len());
    let mut holders = vec![0usize; wanted.len()];
    let mut counts = vec![0u32; wanted.len()];
    let mut hits: Vec<(usize, usize, u32)> = Vec::new();
    let mut total = 0u64;
    for (index, chunk) in chunks.iter().enumerate() {
        counts.iter_mut().for_each(|count| *count = 0);
        let mut length = 0u32;
        for term in lexical_terms(&chunk.content) {
            length = length.saturating_add(1);
            if let Ok(at) = wanted.binary_search(&term) {
                counts[at] += 1;
            }
        }
        lengths.push(length);
        total += u64::from(length);
        for (at, count) in counts.iter().enumerate() {
            if *count > 0 {
                holders[at] += 1;
                hits.push((index, at, *count));
            }
        }
    }
    let average_length = if total == 0 {
        1.0
    } else {
        total as f32 / chunks.len() as f32
    };

    let weights: Vec<f32> = holders
        .iter()
        .map(|holders| term_weight(chunks.len(), *holders))
        .collect();
    let mut accumulated = vec![0f32; chunks.len()];
    if hits.is_empty() {
        return Vec::new();
    }
    for (index, at, count) in hits {
        accumulated[index] += bm25(weights[at], count, lengths[index], average_length);
    }
    let mut scored: Vec<(usize, f32)> = accumulated
        .into_iter()
        .enumerate()
        .filter(|(_, score)| *score > 0.0)
        .map(|(index, score)| (index, score * ranking_boost(&chunks[index])))
        .collect();
    select_top_k(&mut scored, top_k);
    scored
        .iter()
        .take(top_k)
        .map(|&(index, score)| CodeSearchResult {
            chunk: chunks[index].clone(),
            score,
            similarity: None,
        })
        .collect()
}

#[cfg(test)]
mod tests {

    #[test]
    fn search_ranking_recognizes_test_and_example_path_components() {
        use super::{ranking_boost, CodeChunk};

        for (file_path, expected) in [
            ("testing.rs", 1.0),
            ("src/testament/item.rs", 1.0),
            ("src/example_config/item.rs", 1.0),
            ("test/item.rs", 0.85),
            ("src/tests/item.rs", 0.85),
            ("test_item.py", 0.85),
            ("src/item_test.go", 0.85),
            ("examples/item.rs", 0.9),
            ("src/example/item.rs", 0.9),
            ("examples/tests/item.rs", 0.85 * 0.9),
        ] {
            let chunk = CodeChunk {
                file_path: file_path.into(),
                start_line: 1,
                end_line: 1,
                content: "quokka".into(),
                language: None,
            };
            assert_eq!(ranking_boost(&chunk), expected, "{file_path}");
        }
    }

    /// A query, and the one place in the tree that answers it.
    struct Judged {
        query: String,
        file: String,
        /// A line the answering chunk must cover, or 0 to judge by file alone.
        line: usize,
    }

    /// Queries that describe what the code does, read from `tests/search-queries.txt`.
    ///
    /// Kept out of `src/` because everything under it is indexed: as a Rust
    /// array here, the table answered its own first query better than the code
    /// that query was about.
    fn intent_queries() -> Vec<Judged> {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/search-queries.txt");
        let text = std::fs::read_to_string(&path).expect("the judged queries are readable");
        let queries: Vec<Judged> = text
            .lines()
            .filter(|line| !line.trim_start().starts_with('#') && !line.trim().is_empty())
            .map(|line| {
                let (file, query) = line
                    .split_once('\t')
                    .unwrap_or_else(|| panic!("no tab in {:?}", line));
                Judged {
                    query: query.trim().to_string(),
                    file: file.trim().to_string(),
                    line: 0,
                }
            })
            .collect();
        assert!(queries.len() >= 8, "only {} judged queries", queries.len());
        queries
    }

    /// Every documented item in the tree becomes a query that asks for itself.
    ///
    /// Written by nobody for this test, so it cannot be tuned to flatter either
    /// ranking, and large enough that one lucky query changes nothing.
    fn judged_queries(root: &std::path::Path) -> Vec<Judged> {
        let declarations = [
            "pub fn ",
            "fn ",
            "pub struct ",
            "struct ",
            "pub const ",
            "const ",
            "pub enum ",
            "enum ",
            "pub trait ",
            "trait ",
            "pub async fn ",
            "async fn ",
        ];
        let mut out: Vec<Judged> = intent_queries();
        for path in walk_code_files(root) {
            let file = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .to_string();
            // This file's own doc comments are left out. They are a tenth of the
            // tree's, most of them were written by the change the measurement is
            // here to judge, and a benchmark must not be allowed to grade itself
            // on text its author wrote for it.
            if file == "code_search.rs" {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let mut doc: Vec<String> = Vec::new();
            for (offset, line) in text.lines().enumerate() {
                let line = line.trim();
                if let Some(rest) = line.strip_prefix("///") {
                    doc.push(rest.trim().to_string());
                    continue;
                }
                if line.starts_with("//") || line.is_empty() {
                    continue;
                }
                let declares = declarations.iter().any(|keyword| line.starts_with(keyword));
                if declares && !doc.is_empty() {
                    let query = doc
                        .join(" ")
                        .replace(['`', '[', ']', '*'], "")
                        .split_whitespace()
                        .take(24)
                        .collect::<Vec<_>>()
                        .join(" ");
                    if tokenize(&query).len() >= 8 {
                        out.push(Judged {
                            query,
                            file: file.clone(),
                            line: offset + 1,
                        });
                    }
                }
                doc.clear();
            }
        }
        out
    }

    /// Recall at five and mean reciprocal rank of one ranking over the queries.
    fn measure(
        index: &CodeSearchIndex,
        queries: &[&Judged],
        rank: impl Fn(&CodeSearchIndex, &str, usize) -> Vec<CodeSearchResult>,
    ) -> (usize, f64) {
        let mut hits = 0usize;
        let mut reciprocal = 0.0f64;
        for judged in queries {
            let results = rank(index, &judged.query, 5);
            let at = results.iter().position(|result| {
                result.chunk.file_path == judged.file
                    && (judged.line == 0
                        || (result.chunk.start_line <= judged.line
                            && judged.line <= result.chunk.end_line))
            });
            if let Some(at) = at {
                hits += 1;
                reciprocal += 1.0 / (at + 1) as f64;
            }
        }
        (hits, reciprocal / queries.len() as f64)
    }

    #[test]
    fn an_identifier_is_indexed_whole_and_in_parts() {
        let terms = lexical_terms("fn locateBoundary_at(x) { SCREAMING_CASE }");
        for wanted in [
            "locateboundary_at",
            "locate",
            "boundary",
            "at",
            "screaming_case",
            "screaming",
            "case",
        ] {
            assert!(terms.contains(&wanted.to_string()), "missing {}", wanted);
        }
    }

    #[test]
    fn one_surviving_word_of_an_identifier_is_still_indexed() {
        // The single-letter pieces are dropped first, so these identifiers came
        // out with exactly one part and were indexed whole and nothing else.
        for (identifier, word) in [
            ("x_coordinate", "coordinate"),
            ("BM25_B", "bm25"),
            ("O_NOFOLLOW", "nofollow"),
            ("_config", "config"),
        ] {
            let terms = lexical_terms(identifier);
            assert!(
                terms.contains(&word.to_string()),
                "{} did not index {}: {:?}",
                identifier,
                word,
                terms
            );
        }
    }

    /// The same case through the ranking: the word must find the definition.
    #[test]
    fn a_word_inside_an_identifier_finds_its_definition() {
        let chunks = vec![
            CodeChunk {
                file_path: "other.rs".into(),
                start_line: 1,
                end_line: 2,
                content: "fn unrelated() { nothing_here(); }".into(),
                language: Some("rust".into()),
            },
            CodeChunk {
                file_path: "geom.rs".into(),
                start_line: 1,
                end_line: 2,
                content: "pub fn x_coordinate(p: Point) -> f32 { p.x }".into(),
                language: Some("rust".into()),
            },
        ];
        let results = search_keyword(&chunks, "coordinate", 2);
        assert_eq!(
            results.first().map(|r| r.chunk.file_path.as_str()),
            Some("geom.rs"),
            "the word did not reach the identifier: {:?}",
            results
                .iter()
                .map(|r| &r.chunk.file_path)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_corpus_order_does_not_come_from_the_filesystem() {
        // Chunk order decides every tie in the ranking. `read_dir` returns files
        // in the order the directory was written, so the same tree ranked
        // differently on two machines until this was sorted.
        let root = sample_tree(
            "sorted",
            &[
                ("zz.rs", "fn zz() {}"),
                ("mm.rs", "fn mm() {}"),
                ("aa.rs", "fn aa() {}"),
            ],
        );
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub/bb.rs"), "fn bb() {}").unwrap();
        let found = walk_code_files(&root);
        let mut sorted = found.clone();
        sorted.sort();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(found, sorted, "the walk is not in a reproducible order");
    }

    #[test]
    fn a_lone_ranking_scores_at_most_a_half() {
        // The score has to mean one thing on every path. Half of it says one
        // ranking answered and the other did not.
        let alone = fuse(&[(1usize, 0.9f32), (2, 0.8)], &[], LEXICAL_WEIGHT);
        let mut alone = alone;
        select_top_k(&mut alone, 2);
        assert!(
            (alone[0].1 - 0.5).abs() < 1e-6,
            "a lone first place scored {}",
            alone[0].1
        );
        let both = fuse(&[(1usize, 0.9f32)], &[(1usize, 4.0f32)], LEXICAL_WEIGHT);
        assert!(
            (both[0].1 - 1.0).abs() < 1e-6,
            "leading both scored {}",
            both[0].1
        );
        // And an empty query reaches neither half.
        assert!(fuse(&[], &[], LEXICAL_WEIGHT).is_empty());
    }

    #[test]
    fn a_single_word_token_is_counted_once() {
        // The whole token and its only part are the same string, so adding both
        // would double every ordinary word's term frequency.
        let terms = lexical_terms("budget");
        assert_eq!(terms, vec!["budget".to_string()]);
    }

    #[test]
    fn splitting_an_identifier_keeps_digits_and_drops_single_letters() {
        assert_eq!(split_identifier("sha256Digest"), vec!["sha256", "digest"]);
        assert_eq!(split_identifier("a_window"), vec!["window"]);
        assert_eq!(split_identifier("HTTPServer"), vec!["http", "server"]);
        assert_eq!(
            split_identifier("parseHTTPResponse"),
            vec!["parse", "http", "response"]
        );
        assert_eq!(split_identifier("HTTP"), vec!["http"]);
        assert_eq!(split_identifier("ÉÉServeur"), vec!["éé", "serveur"]);
    }

    #[test]
    fn a_multibyte_identifier_splits_on_character_boundaries() {
        // `piece[start..at]` is a byte slice, so a non-ascii character before an
        // uppercase one would panic if the offsets were counted in characters.
        let terms = lexical_terms("fn médiaValor() {}");
        assert!(terms.contains(&"média".to_string()), "{:?}", terms);
        assert!(terms.contains(&"valor".to_string()), "{:?}", terms);
    }

    /// Two chunks, each holding one query word. The rare word must win.
    #[test]
    fn a_rare_term_outweighs_a_common_one() {
        let mut chunks = Vec::new();
        // "window" is everywhere; "orphaned" is in one chunk only.
        for index in 0..20 {
            chunks.push(CodeChunk {
                file_path: format!("common{}.rs", index),
                start_line: 1,
                end_line: 2,
                content: "fn resize_window() { window(); window(); }".into(),
                language: Some("rust".into()),
            });
        }
        chunks.push(CodeChunk {
            file_path: "rare.rs".into(),
            start_line: 1,
            end_line: 2,
            content: "fn reap() { orphaned(); }".into(),
            language: Some("rust".into()),
        });
        let results = search_keyword(&chunks, "window orphaned", 3);
        assert_eq!(
            results[0].chunk.file_path,
            "rare.rs",
            "the common term outranked the rare one: {:?}",
            results
                .iter()
                .map(|r| (&r.chunk.file_path, r.score))
                .collect::<Vec<_>>()
        );
    }

    /// The case the dense half cannot see: an identifier spelled as two words.
    #[test]
    fn an_identifier_beats_prose_that_only_mentions_the_words() {
        let chunks = vec![
            CodeChunk {
                file_path: "prose.rs".into(),
                start_line: 1,
                end_line: 3,
                content: "// We locate the window and then find the boundary of it,
                          // because the boundary has to be somewhere we can locate.
"
                .into(),
                language: Some("rust".into()),
            },
            CodeChunk {
                file_path: "def.rs".into(),
                start_line: 1,
                end_line: 2,
                content: "pub fn locate_boundary(hint: usize) -> usize { hint }".into(),
                language: Some("rust".into()),
            },
        ];
        let results = search_keyword(&chunks, "locate boundary", 2);
        assert_eq!(
            results[0].chunk.file_path,
            "def.rs",
            "the definition lost to prose: {:?}",
            results
                .iter()
                .map(|r| (&r.chunk.file_path, r.score))
                .collect::<Vec<_>>()
        );
    }

    /// A directory of small files, for the tests that need a real index.
    fn sample_tree(name: &str, files: &[(&str, &str)]) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("rupi-{}-{}", name, uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        for (file, body) in files {
            std::fs::write(root.join(file), body).unwrap();
        }
        root
    }

    #[test]
    fn an_absurd_result_count_is_not_an_overflow() {
        // `search` is public, and the pool is ten times what the caller asked
        // for. A plain multiplication panicked here on a debug build.
        assert_eq!(fusion_pool(usize::MAX, 7), 7);
        assert_eq!(fusion_pool(0, 7), 7);
        assert_eq!(fusion_pool(5, 3), 3);
    }

    /// The fused order must not depend on how a hash map felt like iterating.
    ///
    /// Every `HashMap` in a process gets its own hasher seed, so repeating the
    /// fusion inside one test really does vary the order it comes out in. Only
    /// the comparator's tiebreak on the chunk index makes the result stable, and
    /// without it a search would return the same chunks in a different order
    /// every call.
    #[test]
    fn the_fusion_does_not_depend_on_hash_order() {
        let dense = [(5usize, 0.9f32), (3, 0.8), (1, 0.7), (9, 0.6)];
        let lexical = [(1usize, 4.0f32), (3, 3.0), (5, 2.0), (7, 1.0)];
        let order = |weight: f32| {
            let mut scored = fuse(&dense, &lexical, weight);
            select_top_k(&mut scored, 4);
            scored
        };
        let first = order(LEXICAL_WEIGHT);
        assert_eq!(first.len(), 4);
        for _ in 0..50 {
            assert_eq!(first, order(LEXICAL_WEIGHT), "the fused order changed");
        }
        // A chunk both rankings put first must beat one that leads only a single
        // ranking, which is the whole claim reciprocal rank fusion makes.
        let both = fuse(&[(2usize, 1.0f32)], &[(2usize, 1.0f32)], LEXICAL_WEIGHT);
        let one = fuse(&[(2usize, 1.0f32)], &[(4usize, 1.0f32)], LEXICAL_WEIGHT);
        assert!(both[0].1 > one.iter().map(|(_, score)| *score).fold(0.0, f32::max));
    }

    #[test]
    #[ignore = "requires live provider credentials or downloaded model; run explicitly with --ignored"]
    fn a_query_no_term_reaches_still_returns_the_dense_ranking() {
        let root = sample_tree(
            "nolex",
            &[
                (
                    "a.rs",
                    "fn authenticate(user: &str) -> bool { user == \"admin\" }",
                ),
                (
                    "b.rs",
                    "fn connect(url: &str) -> Socket { Socket::open(url) }",
                ),
            ],
        );
        let index = CodeSearchIndex::build(&root).expect("index");
        // No chunk holds either term, so BM25 reaches nothing. The dense ranking
        // was the whole answer before the fusion, and it must still be an answer.
        let results = index.search("zzqqxx yywwvv", 5);
        let _ = std::fs::remove_dir_all(&root);
        assert!(
            !results.is_empty(),
            "a query with no lexical match returned nothing"
        );
    }

    #[test]
    #[ignore = "requires live provider credentials or downloaded model; run explicitly with --ignored"]
    fn the_fused_order_is_the_same_every_run() {
        let root = sample_tree(
            "stable",
            &[
                (
                    "auth.rs",
                    "fn authenticate(user: &str) -> bool { user == \"root\" }",
                ),
                (
                    "server.rs",
                    "fn listen(port: u16) { bind_tcp_socket(port) }",
                ),
                ("db.rs", "fn connect_database(url: &str) { pool_open(url) }"),
                ("util.rs", "fn retry(times: u32) { for _ in 0..times {} }"),
            ],
        );
        let index = CodeSearchIndex::build(&root).expect("index");
        // The fused scores come out of a hash map, whose iteration order changes
        // between runs. Only the comparator's index tiebreak makes this stable.
        let order = |results: &[CodeSearchResult]| {
            results
                .iter()
                .map(|r| (r.chunk.file_path.clone(), r.chunk.start_line))
                .collect::<Vec<_>>()
        };
        let first = order(&index.search("authenticate a user", 4));
        for _ in 0..5 {
            assert_eq!(
                first,
                order(&index.search("authenticate a user", 4)),
                "the order changed between runs"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Over the cap the lexical half is not built, and nothing of it is kept.
    ///
    /// The bulk of this corpus is sparse files of NUL bytes, just under the
    /// per-file limit so they still count toward the cap. They are read, and
    /// they chunk, but they hold no term at all, so the test stays fast instead
    /// of tokenizing ten real megabytes on every `cargo test`.
    ///
    /// Shell files, because they have no tree-sitter grammar here and so take
    /// the cheap line chunker.
    #[test]
    fn a_corpus_over_the_cap_keeps_the_dense_ranking_alone() {
        let root = std::env::temp_dir().join(format!("rupi-cap-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let line = "echo one two three four five six seven eight nine ten eleven twelve\n";
        let mut cache = CachedRepository::default();
        let mut encode = |texts: &[String]| -> Result<Vec<Vec<f32>>, AgentError> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        };

        // Under the cap first, so the counts really are cached before the corpus
        // grows past it. A repository that crosses the line must not keep them.
        std::fs::write(root.join("a.sh"), line.repeat(100 * 1024 / line.len())).unwrap();
        std::fs::write(root.join("b.sh"), line.repeat(100 * 1024 / line.len())).unwrap();
        let small = cache.refresh(&root, &mut encode).unwrap();
        assert_eq!(small.lexical.lengths.len(), small.chunks.len());
        assert!(
            small.chunks.len() > 100,
            "only {} chunks",
            small.chunks.len()
        );
        assert!(cache.files.values().all(|file| !file.terms.is_empty()));

        for name in 0..10 {
            let path = root.join(format!("big{:02}.sh", name));
            std::fs::File::create(&path)
                .unwrap()
                .set_len(900_000)
                .unwrap();
        }
        let big = cache.refresh(&root, &mut encode).unwrap();
        let chunks = big.chunks.len();
        let lexical = big.lexical.lengths.len();
        let kept: usize = cache.files.values().map(|file| file.terms.len()).sum();
        let answered = big.search("three four five", 3).len();

        // And back under it. Every file's stamp still matches, so nothing is
        // re-read: the counts have to be rebuilt from the cached chunks or the
        // index comes out holding terms for some files and not others.
        for name in 0..10 {
            std::fs::remove_file(root.join(format!("big{:02}.sh", name))).unwrap();
        }
        // One of the two real files changes as well, which is the dangerous
        // shape: without the rebuild, that file alone would have counts and the
        // posting lists would number chunks belonging to the other one.
        std::fs::write(root.join("a.sh"), line.repeat(100 * 1024 / line.len() + 7)).unwrap();
        let back = cache.refresh(&root, &mut encode).unwrap();
        let back_lexical = back.lexical.lengths.len();
        let _ = std::fs::remove_dir_all(&root);

        assert!(
            chunks > small.chunks.len(),
            "the big files were not indexed"
        );
        assert_eq!(lexical, 0, "the lexical half was built past the cap");
        assert_eq!(kept, 0, "the cached term counts were not dropped");
        assert!(back.chunks.len() > 100, "the corpus did not come back");
        assert_eq!(
            back_lexical,
            back.chunks.len(),
            "coming back under the cap left the lexical index partial"
        );
        for (term, postings) in &back.lexical.postings {
            for (chunk, _) in postings {
                assert!(
                    back.chunks[*chunk as usize]
                        .content
                        .to_lowercase()
                        .contains(term.split('_').next().unwrap_or(term)),
                    "posting for {:?} points at {:?}",
                    term,
                    back.chunks[*chunk as usize].file_path
                );
            }
        }
        // Search still answers; the fake two-dimensional embeddings cannot match
        // a real query embedding, so the dense half finds nothing to return.
        assert_eq!(answered, 0, "a fake embedding matched a real query");
    }

    /// One huge generated file must not switch the keyword half off.
    ///
    /// The cap is about what the index holds. A file over the per-file limit is
    /// indexed as nothing, so counting its bytes turned the keyword ranking off
    /// for a repository that had almost nothing in it.
    #[test]
    fn a_file_too_big_to_index_does_not_count_against_the_cap() {
        let root = std::env::temp_dir().join(format!("rupi-huge-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("small.sh"), "echo alpha_term\n").unwrap();
        std::fs::File::create(root.join("generated.sh"))
            .unwrap()
            .set_len(9 * 1024 * 1024)
            .unwrap();
        let mut cache = CachedRepository::default();
        let mut encode = |texts: &[String]| -> Result<Vec<Vec<f32>>, AgentError> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        };
        let index = cache.refresh(&root, &mut encode).unwrap();
        let lengths = index.lexical.lengths.len();
        let chunks = index.chunks.len();
        let found = index.lexical.postings.contains_key("alpha_term");
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(lengths, chunks, "the keyword half was switched off");
        assert!(found, "the one real file was not indexed");
    }

    /// A refresh that fails past the cap must not leave the counts half kept.
    ///
    /// `refresh` can return early — a file deleted between the walk and the
    /// stat, an embedding call that fails — and `src/tools.rs` treats that as an
    /// ordinary fall back to keyword search, leaving the cache behind. If the
    /// run that failed had already written an empty term list for one file, the
    /// next refresh under the cap would merge counts for some files and not
    /// others, and number its postings from the wrong offset.
    #[test]
    fn a_failed_refresh_past_the_cap_leaves_nothing_crossed() {
        let root = std::env::temp_dir().join(format!("rupi-crossed-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a.sh"), "echo alpha_term\n").unwrap();
        std::fs::write(root.join("m.sh"), "echo mike_term\n").unwrap();
        let mut cache = CachedRepository::default();
        let mut encode = |texts: &[String]| -> Result<Vec<Vec<f32>>, AgentError> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        };
        cache.refresh(&root, &mut encode).unwrap();

        // Past the cap, with both real files changed, and the second embedding
        // call refused. The first file is inserted with no counts; the second
        // ends the refresh.
        for name in 0..10 {
            let path = root.join(format!("big{:02}.sh", name));
            std::fs::File::create(&path)
                .unwrap()
                .set_len(900_000)
                .unwrap();
        }
        std::fs::write(root.join("a.sh"), "echo alpha_term alpha_term\n").unwrap();
        std::fs::write(root.join("m.sh"), "echo mike_term mike_term\n").unwrap();
        let mut calls = 0;
        let mut failing = |texts: &[String]| -> Result<Vec<Vec<f32>>, AgentError> {
            calls += 1;
            if calls >= 2 {
                return Err(AgentError::Config("refused".into()));
            }
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        };
        assert!(
            cache.refresh(&root, &mut failing).is_err(),
            "the refresh should fail"
        );

        // Back under the cap, as if the agent deleted the generated files.
        for name in 0..10 {
            std::fs::remove_file(root.join(format!("big{:02}.sh", name))).unwrap();
        }
        let index = cache.refresh(&root, &mut encode).unwrap();
        let mut crossed: Vec<(String, String)> = Vec::new();
        for (term, postings) in &index.lexical.postings {
            for (chunk, _) in postings {
                let chunk = &index.chunks[*chunk as usize];
                if !chunk.content.to_lowercase().contains(term.as_str()) {
                    crossed.push((term.clone(), chunk.file_path.clone()));
                }
            }
        }
        let lengths = index.lexical.lengths.len();
        let chunks = index.chunks.len();
        let _ = std::fs::remove_dir_all(&root);
        assert!(
            crossed.is_empty(),
            "postings point at the wrong chunks: {:?}",
            crossed
        );
        assert_eq!(lengths, chunks, "the index came back with half the counts");
    }

    #[test]
    fn a_changed_file_keeps_the_lexical_index_aligned_with_the_chunks() {
        // The posting lists carry chunk indices into a vector the refresh
        // rebuilds. If the two came out of step, every result would name the
        // wrong file, and nothing in a score would show it.
        let root = sample_tree(
            "align",
            &[
                ("one.rs", "fn one() { lonely_term(); }\n"),
                ("two.rs", "fn two() {}\n"),
            ],
        );
        let mut cache = CachedRepository::default();
        let mut encode = |texts: &[String]| -> Result<Vec<Vec<f32>>, AgentError> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        };
        let first = cache.refresh(&root, &mut encode).unwrap();
        assert_eq!(first.lexical.lengths.len(), first.chunks.len());
        std::fs::write(
            root.join("one.rs"),
            "fn one() {}\nfn also() { lonely_term(); }\nfn third() {}\n",
        )
        .unwrap();
        std::fs::write(root.join("three.rs"), "fn three() { another(); }\n").unwrap();
        let second = cache.refresh(&root, &mut encode).unwrap();
        assert_eq!(second.lexical.lengths.len(), second.chunks.len());
        // The term is in one chunk, and that chunk must be the one holding it.
        let postings = second
            .lexical
            .postings
            .get("lonely_term")
            .expect("the term is indexed");
        for (chunk, _) in postings {
            assert!(
                second.chunks[*chunk as usize]
                    .content
                    .contains("lonely_term"),
                "posting points at {:?}",
                second.chunks[*chunk as usize].file_path
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// What the fusion is worth, measured, including where it is worth nothing.
    ///
    /// Two query families, because neither alone would be honest. The doc
    /// comments are many and were written by nobody for this test, but their
    /// words are literally in the chunk they ask for, so they flatter keyword
    /// matching. The intent queries describe what the code does instead of
    /// quoting it, which is the case embeddings exist for, but there are twelve.
    ///
    /// What both families agree on, and what this asserts: fusing is better than
    /// the embedding ranking alone, by about 24 queries of 250 and 0.08 of mean
    /// reciprocal rank on the doc comments, and by one query of twelve on the
    /// intent set. That is the comparison that matters, because the embedding
    /// ranking alone is what this tool shipped before.
    ///
    /// What they do not agree on, and what this deliberately does not assert:
    /// whether fusing beats the keyword ranking alone. On the doc comments the
    /// keyword ranking is ahead on mean reciprocal rank and a single query
    /// behind on recall; on the intent queries the two are identical. Keywords
    /// alone would also mean no `similarity` to report and nothing for a query
    /// that shares no word with the code it wants, so the fusion is the choice
    /// that does not bet on one family being the real one. Anyone with a better
    /// query set should run this and decide again.
    ///
    /// Ignored by default because it loads the embedding model, which the test
    /// gate does not download. Run it with:
    ///
    /// ```text
    /// cargo test --lib code_search::tests::fusing -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "requires live provider credentials or downloaded model; run explicitly with --ignored"]
    fn fusing_beats_the_embedding_ranking() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let index = CodeSearchIndex::build(&root).expect("index this crate");
        let queries = judged_queries(&root);
        let intent: Vec<&Judged> = queries.iter().filter(|judged| judged.line == 0).collect();
        // The one number sold as calibrated has to stay inside the range the
        // output legend promises. It was the cosine times the ranking boost, so
        // a definition outside a test directory reported 1.149 out of 1.
        for judged in &queries {
            for result in index.search(&judged.query, 5) {
                let similarity = result.similarity.expect("the model ran");
                assert!(
                    (0.0..=1.0).contains(&similarity),
                    "similarity {} is outside 0 to 1 for {:?}",
                    similarity,
                    judged.query
                );
            }
        }
        assert!(
            queries.len() > 100 && intent.len() > 8,
            "too few judged queries to mean anything: {} and {}",
            queries.len(),
            intent.len()
        );

        // 0 is the dense ranking alone. A weight far above any rank reward is the
        // lexical ranking alone, give or take chunks that neither reached.
        const DENSE_ONLY: f32 = 0.0;
        const LEXICAL_ONLY: f32 = 1_000.0;
        let sweep = |queries: &[&Judged], label: &str| -> Vec<(f32, usize, f64)> {
            eprintln!("{} ({} queries)", label, queries.len());
            [DENSE_ONLY, 0.5, LEXICAL_WEIGHT, 2.0, 6.0, LEXICAL_ONLY]
                .iter()
                .map(|&weight| {
                    let (hits, mrr) = measure(&index, queries, |index, query, k| {
                        let pool = fusion_pool(k, index.chunks.len());
                        let mut cosines = Vec::new();
                        let mut dense = index.dense_scores(query, &mut cosines);
                        select_top_k(&mut dense, pool);
                        let mut lexical = index.lexical.score(query, &index.boosts);
                        select_top_k(&mut lexical, pool);
                        if lexical
                            .first()
                            .is_none_or(|(_, best)| *best < MIN_LEXICAL_EVIDENCE)
                        {
                            lexical.clear();
                        }
                        if lexical.is_empty() {
                            return index.results(&dense, k, None);
                        }
                        let mut scored = fuse(&dense, &lexical, weight);
                        select_top_k(&mut scored, k);
                        index.results(&scored, k, None)
                    });
                    eprintln!(
                        "  lexical weight {:>7.2}: recall@5 {:>3}/{} MRR {:.4}",
                        weight,
                        hits,
                        queries.len(),
                        mrr
                    );
                    (weight, hits, mrr)
                })
                .collect()
        };
        let pick = |sweep: &[(f32, usize, f64)], weight: f32| -> (usize, f64) {
            let found = sweep
                .iter()
                .find(|(swept, _, _)| (*swept - weight).abs() < f32::EPSILON)
                .expect("weight was swept");
            (found.1, found.2)
        };

        let all: Vec<&Judged> = queries.iter().collect();
        let documented = sweep(&all, "doc comments");
        let (dense_hits, dense_mrr) = pick(&documented, DENSE_ONLY);
        let (fused_hits, fused_mrr) = pick(&documented, LEXICAL_WEIGHT);
        assert!(
            fused_hits > dense_hits + 10,
            "fusing found little the dense ranking missed: {} vs {}",
            fused_hits,
            dense_hits
        );
        assert!(
            fused_mrr > dense_mrr + 0.04,
            "fusing ranked little better than the dense half: {:.4} vs {:.4}",
            fused_mrr,
            dense_mrr
        );

        let intents = sweep(&intent, "intent");
        let (dense_found, dense_mrr) = pick(&intents, DENSE_ONLY);
        let (_, lexical_mrr) = pick(&intents, LEXICAL_ONLY);
        let (fused_found, fused_mrr) = pick(&intents, LEXICAL_WEIGHT);
        assert!(
            fused_found > dense_found && fused_mrr > dense_mrr,
            "on queries that do not quote the code, fusing is no better than the \
             embeddings alone: dense {} at {:.4}, fused {} at {:.4}",
            dense_found,
            dense_mrr,
            fused_found,
            fused_mrr
        );
        assert!(
            fused_mrr >= lexical_mrr,
            "on queries that do not quote the code, the keyword ranking alone is \
             ahead: {:.4} against {:.4} — read this test's own doc comment before \
             changing the weight, and bring a bigger query set",
            lexical_mrr,
            fused_mrr
        );
    }

    #[test]
    fn source_read_stops_one_byte_after_the_indexing_limit() {
        let bytes = vec![b'x'; MAX_INDEXED_FILE_BYTES as usize + 2];
        let mut stream = std::io::Cursor::new(&bytes);
        assert!(read_indexable_source(&mut stream).is_none());
        assert_eq!(stream.position(), MAX_INDEXED_FILE_BYTES + 1);
        assert_eq!(
            read_indexable_source(&bytes[..MAX_INDEXED_FILE_BYTES as usize])
                .unwrap()
                .len() as u64,
            MAX_INDEXED_FILE_BYTES
        );
    }

    #[test]
    fn typescript_grammar_matches_the_source_extension() {
        for (path, source) in [
            ("fixture.ts", "const value = <number>input;"),
            ("fixture.tsx", "const view = <section>Hello</section>;"),
        ] {
            let ext = Path::new(path).extension().unwrap().to_str().unwrap();
            let language = language_for_ext(ext).unwrap();
            let mut parser = Parser::new();
            parser
                .set_language(&tree_sitter_language(language, path).unwrap())
                .unwrap();
            let tree = parser.parse(source, None).unwrap();
            assert!(
                !tree.root_node().has_error(),
                "{path}: {}",
                tree.root_node().to_sexp()
            );
        }
    }

    #[test]
    fn a_multibyte_character_does_not_panic_the_chunker() {
        // A box-drawing character in a source file took the whole process down:
        // the chunk ended right after it, and `end - 1` landed inside it.
        let content = "fn draw() {\n    println!(\"───────\");\n}\n";
        let chunks = chunk_file("src/draw.rs", content, Some("rust".to_string()));
        assert!(!chunks.is_empty(), "nothing was chunked");
        for chunk in &chunks {
            assert!(
                content.contains(chunk.content.trim_end()),
                "a chunk is not a slice of the file"
            );
        }

        // The same, with the character at every offset of a long line, which is
        // where the arithmetic lands in the middle of one.
        for pad in 0..12 {
            let line = format!(
                "// {}─ a comment that keeps going{}\n",
                " ".repeat(pad),
                "x".repeat(400)
            );
            let source = line.repeat(30);
            let chunks = chunk_file("src/pad.rs", &source, None);
            assert!(!chunks.is_empty(), "nothing was chunked at pad {}", pad);
        }
    }

    #[test]
    fn chunking_skips_standalone_blank_spans() {
        let line = "x".repeat(DESIRED_CHUNK_LENGTH);
        for newline in ["\n", "\r\n"] {
            let source = [line.as_str(), &" ".repeat(1500), "second", ""].join(newline);
            let chunks = chunk_file("fixture.sh", &source, None);
            assert_eq!(chunks.len(), 2);
            assert_eq!((chunks[0].start_line, chunks[1].start_line), (1, 3));
        }
    }

    #[test]
    fn chunk_ranges_include_the_first_byte_of_each_line() {
        let long_line = "─".repeat(501);
        for newline in ["\n", "\r\n"] {
            let source = ["", long_line.as_str(), "─"].join(newline);
            let chunks = chunk_file("fixture.sh", &source, None);
            assert_eq!(chunks.len(), 2);
            assert_eq!(chunks[0].start_line, 2);
            assert_eq!(chunks[0].end_line, 2);
            assert_eq!(chunks[1].content, "─");
            assert_eq!(chunks[1].start_line, 3);
            assert_eq!(chunks[1].end_line, 3);
        }
    }
    use super::*;

    #[test]
    fn cached_index_reuses_embeddings_and_refreshes_changes() {
        let root = std::env::temp_dir().join(format!("rupi-cache-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("one.rs"), "fn one() {}\n").unwrap();
        std::fs::write(root.join("two.rs"), "fn two() {}\n").unwrap();
        let mut cache = CachedRepository::default();
        let mut encoded = 0;
        let mut encode = |texts: &[String]| -> Result<Vec<Vec<f32>>, AgentError> {
            encoded += texts.len();
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        };
        let first = cache.refresh(&root, &mut encode).unwrap();
        let second = cache.refresh(&root, &mut encode).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        std::fs::write(root.join("one.rs"), "fn changed_name() {}\n").unwrap();
        let third = cache.refresh(&root, &mut encode).unwrap();
        assert!(!Arc::ptr_eq(&second, &third));
        assert!(third
            .chunks
            .iter()
            .any(|c| c.content.contains("changed_name")));
        std::fs::remove_file(root.join("two.rs")).unwrap();
        let fourth = cache.refresh(&root, &mut encode).unwrap();
        assert_eq!(fourth.len(), 1);
        assert_eq!(encoded, 3, "only the edited file should be re-embedded");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn top_k_matches_full_sort() {
        let all = vec![(0, 0.3), (1, 0.9), (2, 0.9), (3, -0.1), (4, 0.5)];
        for k in 0..=all.len() + 1 {
            let mut scored = all.clone();
            select_top_k(&mut scored, k);
            let mut expected = all.clone();
            expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            expected.truncate(k);
            assert_eq!(scored, expected);
        }
    }

    #[test]
    fn chunk_merging_counts_the_bytes_between_children() {
        let source = format!("fn first() {{}}\n{}fn second() {{}}", "\n".repeat(1500));
        let chunks = chunk_file("fixture.rs", &source, Some("rust".into()));
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].content, "fn first() {}");
        assert_eq!(chunks[1].content, "fn second() {}");
        assert_eq!(chunks[1].start_line, 1502);
    }

    #[test]
    fn test_chunk_file_small() {
        let content = "line1\nline2\nline3\n";
        let chunks = chunk_file("test.txt", content, None);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_line, 1);
        assert!(chunks[0].file_path == "test.txt");
    }

    #[test]
    fn test_chunk_file_empty() {
        let chunks = chunk_file("empty.rs", "", Some("rust".into()));
        assert!(chunks.is_empty());
    }

    #[test]
    fn unchanged_content_keeps_its_embeddings() {
        // A permission change, a `touch`, or a tree restored by `rsync -a` moves
        // the status change time on every file without altering a byte. The stamp
        // is deliberately strict enough to notice, so the digest has to stop that
        // from re-embedding the whole repository for nothing.
        let body = "fn alpha() {}\nfn beta() {}\n";
        assert_eq!(content_digest(body), content_digest(body));
        assert_ne!(
            content_digest(body),
            content_digest("fn alpha() {}\nfn gamma() {}\n")
        );
        // Same length, different bytes — the case a length check cannot see.
        assert_ne!(content_digest("aaaa"), content_digest("aaab"));
        assert_eq!(content_digest(""), content_digest(""));
    }

    #[test]
    #[cfg(unix)]
    fn a_same_size_edit_with_a_restored_mtime_is_not_missed() {
        // The realistic case: a checkout, `tar -x`, `rsync -a` or `cp -p` restores
        // the recorded mtime, and a coarse filesystem collides on it anyway. Two
        // revisions of the same size then compared equal, so search served content
        // that no longer existed and missed what did.
        let dir = std::env::temp_dir().join(format!("rupi-stale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.rs");

        std::fs::write(&path, "fn alpha_marker() {}\n").unwrap();
        let first = std::fs::metadata(&path).unwrap();
        let (first_changed, first_inode) = unix_identity(&first);
        let before = FileStamp {
            modified: first.modified().ok(),
            len: first.len(),
            changed: first_changed,
            inode: first_inode,
        };

        // A real checkout or restore happens later, and some filesystems record
        // timestamps coarsely, so give the clock room to move.
        std::thread::sleep(std::time::Duration::from_millis(20));

        // Same byte length, and the modification time put back exactly.
        std::fs::write(&path, "fn omega_marker() {}\n").unwrap();
        let restored = std::fs::File::options().write(true).open(&path).unwrap();
        restored.set_modified(first.modified().unwrap()).unwrap();
        drop(restored);

        let second = std::fs::metadata(&path).unwrap();
        let (second_changed, second_inode) = unix_identity(&second);
        let after = FileStamp {
            modified: second.modified().ok(),
            len: second.len(),
            changed: second_changed,
            inode: second_inode,
        };

        assert_eq!(
            before.modified, after.modified,
            "the test must restore the mtime"
        );
        assert_eq!(
            before.len, after.len,
            "the two revisions must be the same size"
        );
        assert_ne!(
            before, after,
            "a changed file compared equal, so its chunks would be reused"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(unix)]
    fn an_untouched_file_still_compares_equal() {
        // The stamp must not become so strict that nothing is ever reused.
        let dir = std::env::temp_dir().join(format!("rupi-stable-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.rs");
        std::fs::write(&path, "fn stable() {}\n").unwrap();

        let read_stamp = || {
            let m = std::fs::metadata(&path).unwrap();
            let (changed, inode) = unix_identity(&m);
            FileStamp {
                modified: m.modified().ok(),
                len: m.len(),
                changed,
                inode,
            }
        };
        assert_eq!(read_stamp(), read_stamp());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deep_nesting_does_not_abort_the_process() {
        // A stack overflow in Rust aborts; it cannot be caught. A file like this in
        // any indexed repository used to take the whole agent down from a tool call
        // that only reads code.
        for depth in [1_000usize, 20_000, 60_000] {
            let content = format!("x = {}1{};\n", "(".repeat(depth), ")".repeat(depth));
            let chunks = chunk_file("deep.js", &content, Some("javascript".to_string()));
            assert!(!chunks.is_empty(), "depth {} produced no chunks", depth);
        }
    }

    #[test]
    fn test_chunk_file_rust_ast() {
        // Large enough to exceed DESIRED_CHUNK_LENGTH, so chunking really splits.
        // A small file legitimately produces one chunk, which is why the earlier
        // version of this test could not tell AST chunking from a line chunker.
        let mut content = String::new();
        for i in 0..30 {
            content.push_str(&format!(
                "fn function_{i}() -> i32 {{\n    // body marker {i}\n    let a = {i};\n    let b = a * 2;\n    b + {i}\n}}\n\n"
            ));
        }
        let chunks = chunk_file("test.rs", &content, Some("rust".to_string()));

        assert!(
            chunks.len() >= 2,
            "expected a split, got {} chunk(s)",
            chunks.len()
        );

        // The property that distinguishes AST chunking from arbitrary line cuts:
        // a function's signature and its body stay in the same chunk.
        for i in 0..30 {
            let signature = format!("fn function_{i}()");
            let marker = format!("// body marker {i}");
            let holding: Vec<usize> = chunks
                .iter()
                .enumerate()
                .filter(|(_, c)| c.content.contains(&signature))
                .map(|(index, _)| index)
                .collect();
            assert_eq!(
                holding.len(),
                1,
                "function_{i} appears in {} chunks",
                holding.len()
            );
            assert!(
                chunks[holding[0]].content.contains(&marker),
                "function_{i} was split from its own body"
            );
        }
    }

    #[test]
    fn test_chunk_file_python_ast() {
        let content = r#"
def hello():
    print("hello")

def world():
    print("world")

class Foo:
    def bar(self):
        return 42
"#;
        let chunks = chunk_file("test.py", content, Some("python".into()));
        assert!(!chunks.is_empty());
        let all_content: String = chunks
            .iter()
            .map(|c| c.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(all_content.contains("def hello"));
        assert!(all_content.contains("class Foo"));
    }

    #[test]
    fn test_chunk_file_fallback_to_lines() {
        // Unsupported language (markdown) should fall back to line-based chunking
        let content = "# Title\n\nSome text here\n\nMore content\n";
        let chunks = chunk_file("test.md", content, Some("markdown".into()));
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_chunk_file_large_ast() {
        // Generate a file with many large functions - should split into multiple chunks
        let mut content = String::new();
        for i in 0..50 {
            content.push_str(&format!(
                "fn func_{}(x: i32, y: i32, z: i32, a: i32, b: i32) -> i32 {{\n    let result = x + y + z + a + b + {};\n    println!(\"computed {{}}\", result);\n    result\n}}\n\n",
                i, i
            ));
        }
        let chunks = chunk_file("test.rs", &content, Some("rust".into()));
        // Should produce multiple chunks for a large file
        assert!(
            chunks.len() > 1,
            "Expected multiple chunks, got {}",
            chunks.len()
        );
    }

    #[test]
    fn test_language_for_ext() {
        assert_eq!(language_for_ext("rs"), Some("rust"));
        assert_eq!(language_for_ext("py"), Some("python"));
        assert_eq!(language_for_ext("js"), Some("javascript"));
        assert_eq!(language_for_ext("C"), Some("cpp"));
        assert_eq!(language_for_ext("c"), Some("c"));
        assert_eq!(language_for_ext("R"), Some("r"));
        assert_eq!(language_for_ext("nonexistent"), None);
    }

    #[test]
    fn test_tokenize() {
        let tokens = tokenize("hello world, foo_bar!");
        assert!(tokens.contains(&"hello".to_string()));
        assert!(tokens.contains(&"world".to_string()));
        assert!(tokens.contains(&"foo_bar".to_string()));
        assert!(!tokens.contains(&"a".to_string())); // too short
    }

    #[test]
    fn walk_includes_cxx_sources() {
        let dir = sample_tree("cxx", &[("fixture.cxx", "int unique_cpp_symbol();")]);
        let files = walk_code_files(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(files, [dir.join("fixture.cxx")]);
    }

    #[test]
    fn test_walk_code_files() {
        let dir = std::env::temp_dir().join("rupi-code-search-test-walk");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("main.rs"), "fn main() {}").unwrap();
        std::fs::write(dir.join("lib.py"), "def foo(): pass").unwrap();
        std::fs::write(dir.join("readme.md"), "# readme").unwrap();
        std::fs::write(dir.join("notes.txt"), "notes").unwrap();

        let files = walk_code_files(&dir);
        assert!(files.iter().any(|f| f.ends_with("main.rs")));
        assert!(files.iter().any(|f| f.ends_with("lib.py")));
        assert!(!files.iter().any(|f| f.ends_with("readme.md"))); // not a code ext
        assert!(!files.iter().any(|f| f.ends_with("notes.txt"))); // not a code ext
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_walk_code_files_skips_noise_dirs() {
        let dir = std::env::temp_dir().join("rupi-code-search-test-noise");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("node_modules")).unwrap();
        std::fs::write(dir.join("node_modules/pkg.js"), "const x = 1;").unwrap();
        std::fs::write(dir.join("main.js"), "const x = 1;").unwrap();

        let files = walk_code_files(&dir);
        assert!(!files
            .iter()
            .any(|f| f.to_string_lossy().contains("node_modules")));
        assert!(files.iter().any(|f| f.ends_with("main.js")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_search_keyword() {
        let chunks = vec![
            CodeChunk {
                file_path: "auth.rs".into(),
                start_line: 1,
                end_line: 3,
                content: "fn login(username: &str, password: &str) -> bool { true }".into(),
                language: Some("rust".into()),
            },
            CodeChunk {
                file_path: "db.rs".into(),
                start_line: 1,
                end_line: 3,
                content: "fn connect() -> Connection { Connection::new() }".into(),
                language: Some("rust".into()),
            },
        ];

        let results = search_keyword(&chunks, "login", 5);
        assert_eq!(results.len(), 1);
        assert!(results[0].chunk.file_path.contains("auth"));
    }

    #[test]
    fn test_format_results_empty() {
        let formatted = format_results("test", &[]);
        assert!(formatted.contains("No results"));
    }

    #[test]
    fn test_format_results_non_empty() {
        let results = vec![CodeSearchResult {
            chunk: CodeChunk {
                file_path: "src/main.rs".into(),
                start_line: 1,
                end_line: 5,
                content: "fn main() {\n    println!(\"hello\");\n}\n".into(),
                language: Some("rust".into()),
            },
            score: 0.95,
            similarity: Some(0.42),
        }];
        let formatted = format_results("main function", &results);
        assert!(formatted.contains("src/main.rs"));
        assert!(formatted.contains("fn main()"));
    }

    #[test]
    fn formatted_previews_bound_long_lines_at_utf8_boundaries() {
        let exact = "a".repeat(2000);
        let wide = "界".repeat(1000);
        let results = [CodeSearchResult {
            chunk: CodeChunk {
                file_path: "fixture.sh".into(),
                start_line: 1,
                end_line: 6,
                content: format!("{exact}\n{wide}\nthird\nfourth\nfifth\nsixth"),
                language: None,
            },
            score: 1.0,
            similarity: None,
        }];
        let formatted = format_results("fixture", &results);
        let mut preview = formatted.lines().filter_map(|line| line.strip_prefix("  "));
        assert_eq!(preview.next(), Some(exact.as_str()));
        let shortened = preview.next().unwrap();
        assert_eq!(shortened.len(), 1998 + "…".len());
        assert!(shortened.ends_with('…'));
        assert_eq!(
            preview.collect::<Vec<_>>(),
            ["third", "fourth", "fifth", "..."]
        );
    }

    #[test]
    fn test_index_path_empty_dir() {
        let dir = std::env::temp_dir().join("rupi-code-search-test-empty");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let chunks = index_path(&dir);
        assert!(chunks.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_index_path_with_files() {
        let dir = std::env::temp_dir().join("rupi-code-search-test-index");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("hello.rs"), "fn greet() { println!(\"hi\"); }").unwrap();
        std::fs::write(dir.join("utils.py"), "def helper(): pass").unwrap();

        let chunks = index_path(&dir);
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().any(|c| c.file_path.ends_with("hello.rs")));
        assert!(chunks.iter().any(|c| c.file_path.ends_with("utils.py")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_definition_boost_scoring() {
        let chunks = vec![
            CodeChunk {
                file_path: "def.rs".into(),
                start_line: 1,
                end_line: 3,
                content: "fn authenticate(user: &str) -> bool {\n    user == \"admin\"\n}".into(),
                language: Some("rust".into()),
            },
            CodeChunk {
                file_path: "use.rs".into(),
                start_line: 1,
                end_line: 3,
                content: "let is_auth = authenticate(\"admin\");".into(),
                language: Some("rust".into()),
            },
        ];

        let results = search_keyword(&chunks, "authenticate", 5);
        assert!(!results.is_empty());
        assert!(results.iter().any(|r| r.chunk.file_path.contains("def")));
    }
}
