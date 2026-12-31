use anyhow::Result;
use dictract::{corpus, Row};
use serde_json::{json, Value};

#[test]
fn audit_samples_reference_registered_books_and_respect_the_split() -> Result<()> {
    let books = corpus::sources::registry()?;
    let samples: Value = serde_json::from_str(include_str!("../config/audit-samples.json"))?;
    for (name, groups) in samples.as_object().expect("audit sets") {
        let held_out = matches!(
            name.as_str(),
            "reviewed" | "heldout-weak" | "confirm-weak" | "check-pages"
        );
        for key in groups.as_object().expect("book groups").keys() {
            let book = key.parse::<usize>()?;
            assert!(
                books.values().any(|&id| id == book),
                "{name}: unknown book {book}"
            );
            if held_out {
                assert!(
                    corpus::fit::HOLDOUT.contains(&book),
                    "{name}: training book {book}"
                );
            }
        }
    }
    Ok(())
}

fn draft(book: usize, html: &str) -> Result<Value> {
    let r: Row = serde_json::from_value(json!({"word":"sky","html":html}))?;
    Ok(corpus::draft(book, &r)["labels"].clone())
}
#[test]
fn preserves_nested_translations_and_inline_emphasis() -> Result<()> {
    let ls = draft(
        5,
        r#"<span class="HWD">sky</span><span class="POS">noun</span>
 <span class="DEF">the <a href='entry://air'>air</a> above us</span>
 <span class="EXAMPLE"><span class="english">Blue <b>sky</b>.<span class="cn_txt">蓝天。</span></span></span>"#,
    )?;
    assert_eq!(ls[2]["text"], "the air above us");
    assert_eq!(ls[3]["text"], "Blue sky.");
    assert_eq!(ls[4]["role"], "ex_zh");
    assert_eq!(ls[4]["parent"], 3);
    Ok(())
}
#[test]
fn segments_legacy_and_ignores_scripts() -> Result<()> {
    let ls = draft(
        27,
        r"<center><font>árbol</font></center>árbol\n\nm.\n\n树<script>bad</script>",
    )?;
    assert_eq!(ls.as_array().unwrap().len(), 4);
    assert_eq!(ls[2]["role"], "pos");
    assert_eq!(ls[3]["parent"], 2);
    Ok(())
}
#[test]
fn no_truncation_in_annotation() -> Result<()> {
    let ls = draft(1, &"<div class='def'>un ejemplo</div>".repeat(333))?;
    assert_eq!(ls[332]["id"], 332);
    Ok(())
}
#[test]
fn excludes_ruby_readings_and_keeps_sentence() -> Result<()> {
    let ls = draft(
        62,
        "<dl class='example'><dd><ruby>山<rt>やま</rt></ruby>へ行く。</dd></dl>",
    )?;
    assert_eq!(ls[0]["text"], "山へ行く。");
    Ok(())
}
