use anyhow::Result;
use dictract::{inspect, read_rows, validate, Extractor, Row};
fn fixture() -> Row {
    serde_json::from_str(include_str!("../data/v1/help.jsonl")).unwrap()
}

#[test]
fn returns_hierarchy_and_source_text() -> Result<()> {
    fn shared<T: Send + Sync>() {}
    shared::<Extractor>();
    let r = fixture();
    let model = Extractor::load("tests/fixtures/models/tiny.safetensors")?;
    let (out, ls) = model.predict(&r, true)?;
    assert_eq!(out["entries"][0]["senses"].as_array().unwrap().len(), 2);
    assert_eq!(out["entries"][1]["pos"], "noun");
    assert_eq!(
        out["entries"][0]["senses"][1]["examples"][0]["translations"][0],
        "休息一会儿可能会有用。"
    );
    assert_eq!(
        out["entries"][0]["senses"][0]["examples"][1]["text"],
        "I helped my friend move."
    );
    assert_eq!(out["ipa"][0], "/help/");
    assert_eq!(out["idioms"][0], "help yourself");
    assert_eq!(out["phrases"][0], "help out");
    assert_eq!(out["audio_refs"][0], "sound://help.mp3");
    assert_eq!(out["trace"].as_array().unwrap().len(), 27);
    assert_eq!(ls, read_rows("data/v1/dev.jsonl")?.remove(0).labels);
    Ok(())
}
#[test]
fn no_target_or_family_leakage() -> Result<()> {
    let model = Extractor::load("tests/fixtures/models/tiny.safetensors")?;
    let mut r = fixture();
    let (_, pred) = model.predict(&r, false)?;
    r.labels = pred.clone();
    r.labels[0].role = "ignore".into();
    r.family = "another".into();
    r.id = "unrelated".into();
    assert_eq!(model.predict(&r, false)?.1, pred);
    Ok(())
}
#[test]
fn handles_boundaries() -> Result<()> {
    let m = Extractor::load("tests/fixtures/models/tiny.safetensors")?;
    assert!(m.extract("help", "@@@LINK=elsewhere").is_err());
    assert!(m.extract("test", "<script>code()</script>").is_err());
    assert!(m.extract("a", &"<p>a</p>".repeat(257)).is_err());
    let mut r = fixture();
    r.html = "<p>here <b>is</b> text &amp; more.</p><style>bad</style>".into();
    assert_eq!(inspect(r)?["labels"][0]["text"], "here is text & more.");
    assert!(!m.extract("word", "<h1>word</h1>")?["review"]
        .as_array()
        .unwrap()
        .is_empty());
    Ok(())
}
#[test]
fn validate_and_reject_wrong_parent() -> Result<()> {
    let mut r = read_rows("data/v1/train.jsonl")?.remove(0);
    validate(&r)?;
    r.labels
        .iter_mut()
        .find(|n| n.role == "ex_zh")
        .unwrap()
        .parent = Some(0);
    assert!(validate(&r).is_err());
    Ok(())
}
#[test]
fn train_and_reload() -> Result<()> {
    let mut rows = read_rows("data/v1/train.jsonl")?;
    rows.truncate(8);
    let path =
        std::env::temp_dir().join(format!("dictract-test-{}.safetensors", std::process::id()));
    let path = path.to_string_lossy();
    dictract::train::fit(&rows, &path, 1)?;
    let m = Extractor::load(&path)?;
    std::fs::remove_file(path.as_ref())?;
    assert_eq!(m.predict(&rows[0], false)?.1.len(), rows[0].labels.len());
    Ok(())
}

#[test]
fn augmented_checkpoint_is_usable() -> Result<()> {
    let m = Extractor::load("tests/fixtures/models/varied.safetensors")?;
    let r = fixture();
    let result = m.extract(&r.word, &r.html)?;
    assert_eq!(
        result["entries"][0]["senses"][0]["collocations"][0],
        "help a friend"
    );
    assert_eq!(
        result["entries"][0]["senses"][0]["examples"][0]["translations"][0],
        "你能帮我提包吗？"
    );
    assert_eq!(result["entries"][1]["pos"], "noun");
    Ok(())
}
