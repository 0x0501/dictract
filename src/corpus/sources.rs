//! Stable template IDs are independent of the sorted raw file numbers.
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

pub const CONFIG: &str = "config/sources.json";
pub type Registry = BTreeMap<String, usize>;

pub fn registry() -> Result<Registry> {
    let books: Registry =
        serde_json::from_slice(&fs::read(CONFIG).context(CONFIG)?).context(CONFIG)?;
    validate(&books)?;
    Ok(books)
}

fn validate(books: &Registry) -> Result<()> {
    ensure!(!books.is_empty(), "empty {CONFIG}");
    let mut ids = BTreeSet::new();
    for (path, &id) in books {
        ensure!(
            id > 0,
            "{CONFIG}: ID 0 is reserved for synthetic data ({path})"
        );
        ensure!(
            ids.insert(id),
            "{CONFIG}: duplicate template ID {id} ({path})"
        );
    }
    Ok(())
}

pub fn kind(path: &Path) -> String {
    // Finder sidecars can otherwise look like extensionless dictionaries or MDX files.
    if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
        if name == ".DS_Store" || name.starts_with("._") {
            return "metadata".into();
        }
    }
    match path.extension().and_then(|ext| ext.to_str()) {
        None | Some("") => "mdx".into(),
        Some(ext) => ext.to_ascii_lowercase(),
    }
}

fn visit(dir: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let ty = entry.file_type()?;
        if ty.is_dir() {
            visit(&entry.path(), paths)?;
        } else if ty.is_file() {
            paths.push(entry.path());
        }
    }
    Ok(())
}

fn match_files(books: &Registry, paths: &[PathBuf]) -> Result<()> {
    let mut expected: BTreeSet<_> = books.keys().cloned().collect();
    let mut unregistered = Vec::new();
    for path in paths {
        if matches!(kind(path).as_str(), "mdx" | "html") {
            let key = path.to_string_lossy().replace('\\', "/");
            if !expected.remove(&key) {
                unregistered.push(key);
            }
        }
    }
    ensure!(
        unregistered.is_empty() && expected.is_empty(),
        "check {CONFIG}: unregistered files {unregistered:?}, missing files {expected:?}"
    );
    Ok(())
}

/// Check the entire inventory before replacing any raw export.
pub fn inventory(books: &Registry) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    visit(Path::new("dicts"), &mut paths)?;
    paths.sort();
    match_files(books, &paths)?;
    Ok(paths)
}

/// A copied corpus can be used for training without the original dictionaries.
pub fn check_manifest(books: &Registry, manifest: &[Value]) -> Result<()> {
    let mut expected = books.clone();
    for row in manifest {
        let path = row["source"]
            .as_str()
            .context("missing source")?
            .replace('\\', "/");
        let id = row["book"].as_u64().context("missing book ID")? as usize;
        ensure!(
            expected.remove(&path) == Some(id),
            "{path} (ID {id}) does not match {CONFIG}. Run make prepare REBUILD=1"
        );
    }
    ensure!(
        expected.is_empty(),
        "missing shards for {expected:?}. Run make prepare REBUILD=1"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn books() -> Registry {
        Registry::from([("dicts/a".into(), 1), ("dicts/日/b.HTML".into(), 70)])
    }

    #[test]
    fn rejects_reserved_and_reused_template_numbers() {
        let mut registry = books();
        for id in [0, 1] {
            registry.insert("dicts/new.mdx".into(), id);
            assert!(validate(&registry).is_err());
        }
    }

    #[test]
    fn requires_registration_for_text_but_not_resources() -> Result<()> {
        let mut files = vec![
            "dicts/a".into(),
            "dicts/x.mdd".into(),
            "dicts/.DS_Store".into(),
            "dicts/._dictionary.mdx".into(),
            "dicts/日/b.HTML".into(),
        ];
        match_files(&books(), &files)?;
        files.push("dicts/new.MDX".into());
        assert!(match_files(&books(), &files)
            .unwrap_err()
            .to_string()
            .contains("new.MDX"));
        assert!(match_files(&books(), &files[..2]).is_err());
        Ok(())
    }

    #[test]
    fn detects_stale_shards_across_operating_systems() -> Result<()> {
        let mut rows = [
            json!({"source": "dicts\\日\\b.HTML", "book": 70}),
            json!({"source": "dicts/a", "book": 1}),
        ];
        check_manifest(&books(), &rows)?;
        assert!(check_manifest(&books(), &rows[..1]).is_err());
        rows[0]["book"] = json!(2);
        assert!(check_manifest(&books(), &rows).is_err());
        Ok(())
    }
}
