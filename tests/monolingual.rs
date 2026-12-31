use anyhow::Result;
use dictract::{corpus, Extractor, Row};
use serde_json::{json, Value};

fn model() -> Result<Extractor> {
    Extractor::load("tests/fixtures/models/step-5000.safetensors")
}

#[test]
fn concurrent_callers_share_one_extractor() -> Result<()> {
    let model = model()?;
    let rows = dictract::read_rows("data/monolingual.jsonl")?;
    let expected = model.predict_batch(&rows, false)?;
    std::thread::scope(|scope| -> Result<()> {
        let requests: Vec<_> = rows
            .chunks(4)
            .map(|chunk| {
                let model = &model;
                scope.spawn(move || model.predict_batch(chunk, false))
            })
            .collect();
        let mut actual = Vec::new();
        for request in requests {
            actual.extend(request.join().expect("inference thread panicked")?);
        }
        assert_eq!(actual.len(), expected.len());
        for ((page, labels), (reference, gold)) in actual.iter().zip(&expected) {
            assert_eq!(page["id"], reference["id"]);
            assert_eq!(page["entries"], reference["entries"]);
            assert_eq!(labels, gold);
        }
        Ok(())
    })
}

#[test]
fn batched_entries_keep_window_order_and_local_parent_ids() -> Result<()> {
    let model = Extractor::load("tests/fixtures/models/mono-5000.safetensors")?;
    let mut rows = dictract::read_rows("data/monolingual.jsonl")?;
    rows.extend(dictract::read_rows("data/novel.jsonl")?);
    let mut long: Row = serde_json::from_value(json!({"word":"港","html":
        format!("<h1>港</h1>{}", "<p class=def>船が泊まる場所。</p><p class=example>港へ行く。</p>".repeat(69))
    }))?;
    long.id = "long".into();
    rows.insert(3, long);
    rows.extend(
        std::fs::read_to_string("data/multilingual.jsonl")?
            .lines()
            .map(serde_json::from_str::<Row>)
            .collect::<serde_json::Result<Vec<_>>>()?,
    );
    let batch = model.predict_batch(&rows, true)?;
    assert_eq!(batch.len(), rows.len());
    for (row, (value, labels)) in rows.iter().zip(batch) {
        let (single, expected) = model.predict(row, true)?;
        assert_eq!(expected, labels, "{}", row.id);
        assert_eq!(single["entries"], value["entries"]);
        assert_eq!(value["trace"].as_array().unwrap().len(), labels.len());
    }
    Ok(())
}

fn check_empty(value: &Value) {
    match value {
        Value::Array(values) => values.iter().for_each(check_empty),
        Value::Object(fields) => {
            if fields.contains_key("definition") || fields.contains_key("translations") {
                assert_eq!(value["translations"], json!([]));
            }
            assert_ne!(value["role"], "zh");
            assert_ne!(value["role"], "ex_zh");
            fields.values().for_each(check_empty);
        }
        _ => {}
    }
}

#[test]
fn japanese_preserves_reading_and_distinct_senses() -> Result<()> {
    let html = r#"<article lang="ja"><h1>水</h1><span class="yomi">みず</span>
        <span class="hinshi">名詞</span>
        <section><p class="def">透明な液体。</p><p class="example">水を飲む。</p></section>
        <section><p class="def">勝負を一時中断すること。</p>
        <p class="example">水が入る。</p><p class="example">勝負に水を入れる。</p></section></article>"#;
    let y = model()?.extract("", html)?;
    check_empty(&y);
    assert_eq!(y["word"], "水");
    assert_eq!(y["ipa"], json!(["みず"]));
    assert_eq!(y["entries"][0]["pos"], "名詞");
    let senses = &y["entries"][0]["senses"];
    assert_eq!(senses.as_array().unwrap().len(), 2);
    assert_eq!(senses[0]["definition"], "透明な液体。");
    assert_eq!(
        senses[0]["examples"],
        json!([{"text":"水を飲む。","translations":[]}])
    );
    assert_eq!(senses[1]["definition"], "勝負を一時中断すること。");
    assert_eq!(senses[1]["examples"][1]["text"], "勝負に水を入れる。");
    assert_eq!(y["unattached"], json!([]));
    Ok(())
}

#[test]
fn english_without_translations_keeps_grammatical_sections() -> Result<()> {
    let html = r#"<h1>tie</h1><span class="phon">/taɪ/</span>
        <i class="pos">noun</i><span class="def">a piece of clothing</span>
        <q>He wore a tie.</q><div class="collocation">a silk tie</div>
        <i class="pos">verb</i><div class="def">to form a knot</div>
        <blockquote>Tie your shoes.</blockquote><div class="pattern">tie something to something</div>"#;
    let y = model()?.extract("tie", html)?;
    check_empty(&y);
    let entries = &y["entries"];
    assert_eq!(entries[0]["pos"], "noun");
    assert_eq!(
        entries[0]["senses"][0]["examples"][0]["text"],
        "He wore a tie."
    );
    assert_eq!(entries[0]["senses"][0]["collocations"][0], "a silk tie");
    assert_eq!(entries[1]["pos"], "verb");
    assert_eq!(
        entries[1]["senses"][0]["examples"][0]["text"],
        "Tie your shoes."
    );
    assert_eq!(
        entries[1]["senses"][0]["patterns"][0],
        "tie something to something"
    );
    Ok(())
}

#[test]
fn language_is_not_a_translation_marker_and_pos_is_optional() -> Result<()> {
    for (lang, word, definition, example) in [
        (
            "zh-Hans",
            "虹",
            "雨后天空出现的彩色光带。",
            "天空出现一道虹。",
        ),
        ("ja", "雨", "空から落ちる水滴。", "急に雨が降った。"),
        (
            "es",
            "nube",
            "Masa de gotas de agua en el aire.",
            "Una nube cubrió la luna.",
        ),
        (
            "en",
            "frost",
            "a layer of ice crystals",
            "Frost covered the lawn.",
        ),
    ] {
        let html=format!("<h2>{word}</h2><div class='def' lang='{lang}'>{definition}</div><span class='example' lang='{lang}'>{example}</span>");
        let y = model()?.extract("", &html)?;
        check_empty(&y);
        assert!(y["entries"][0]["pos"].is_null());
        assert_eq!(y["entries"][0]["senses"][0]["definition"], definition);
        assert_eq!(y["entries"][0]["senses"][0]["examples"][0]["text"], example);
    }
    Ok(())
}

#[test]
fn untranslated_sense_does_not_inherit_other_senses_translations() -> Result<()> {
    let html = r#"<h1>岸</h1><span class="pos">名詞</span>
        <div class="def">水と陸の境。</div><span class="translation">岸边</span>
        <p class="example">岸に着く。</p><span class="example-cn">到达岸边。</span>
        <div class="def">がけ。</div><p class="example">険しい岸を登る。</p>"#;
    let row: Row = serde_json::from_value(json!({"word":"岸","html":html}))?;
    let m = model()?;
    let y = m.predict(&row, false)?.0;
    let senses = &y["entries"][0]["senses"];
    assert_eq!(senses[0]["translations"], json!(["岸边"]));
    assert_eq!(
        senses[0]["examples"][0]["translations"],
        json!(["到达岸边。"])
    );
    assert_eq!(senses[1]["translations"], json!([]));
    assert_eq!(
        senses[1]["examples"],
        json!([{"text":"険しい岸を登る。","translations":[]}])
    );
    let mono = m.extract(
        "岸",
        "<h1>岸</h1><p class='def'>水と陸の境。</p><p class='example'>岸に着く。</p>",
    )?;
    check_empty(&mono);
    assert_eq!(
        mono["entries"][0]["senses"][0]["examples"][0]["text"],
        "岸に着く。"
    );
    assert_eq!(m.predict(&row, false)?.0, y);
    Ok(())
}

#[test]
fn usage_only_pages_remain_grouped_without_invented_definitions() -> Result<()> {
    let row: Row = serde_json::from_value(json!({"word":"とく",
      "html":"■ とく 【溶く】<br>［1］（卵、粉）を溶く<br>《例 文》<br>・卵を溶く<br>《複合語》<br>・溶き卵<br>■ とく 【解く】<br>（問題、謎）を解く<br>《例 文》<br>・謎を解く<br>《慣用句》<br>・ひもを解く"}))?;
    let draft = corpus::draft(67, &row);
    let (y, labels) = model()?.predict(&row, true)?;
    assert_eq!(draft["labels"], json!(labels));
    check_empty(&y);
    let entries = &y["entries"];
    assert_eq!(entries[0]["senses"], json!([]));
    assert_eq!(
        entries[0]["usage"]["collocations"][0],
        "［1］（卵、粉）を溶く"
    );
    assert_eq!(
        entries[0]["usage"]["examples"],
        json!([{"text":"・卵を溶く","translations":[]}])
    );
    assert_eq!(entries[0]["usage"]["phrases"][0], "・溶き卵");
    assert_eq!(entries[1]["headword"], "■ とく 【解く】");
    assert_eq!(entries[1]["usage"]["examples"][0]["text"], "・謎を解く");
    assert_eq!(entries[1]["usage"]["idioms"][0], "・ひもを解く");
    Ok(())
}

#[test]
fn same_language_examples_under_unfamiliar_classes() -> Result<()> {
    let model = model()?;
    for row in dictract::read_rows("data/novel.jsonl")? {
        if !matches!(row.family.as_str(), "ja" | "zh") {
            continue;
        }
        let (v, p) = model.predict(&row, true)?;
        check_empty(&v);
        assert_eq!(p, row.labels, "{}", row.id);
    }
    Ok(())
}

#[test]
fn an_untitled_fragment_keeps_its_first_field() -> Result<()> {
    let m = model()?;
    let y = m.extract(
        "",
        "<p class='definition'>a tiny creature</p><p class='example'>It crawls.</p>",
    )?;
    assert_eq!(y["headwords"], json!([]));
    assert_eq!(
        y["entries"][0]["senses"][0]["definition"],
        "a tiny creature"
    );
    assert_eq!(
        y["entries"][0]["senses"][0]["examples"][0]["text"],
        "It crawls."
    );
    let y = m.extract("", "<p class='example'>走ってください。</p>")?;
    assert_eq!(
        y["entries"][0]["usage"]["examples"][0]["text"],
        "走ってください。"
    );
    check_empty(&y);
    Ok(())
}

#[test]
fn paired_translations_can_use_class_names_or_language_attributes() -> Result<()> {
    let m = model()?;
    let y = m.extract(
        "虹",
        r#"<h1>虹</h1><p class="def">雨上がりに見える七色の光。</p>
        <span class="zh">彩虹</span><div class="ex">大きな虹が出た。</div>
        <div class="zh">一道大彩虹出现了。</div>"#,
    )?;
    let sense = &y["entries"][0]["senses"][0];
    assert_eq!(sense["translations"], json!(["彩虹"]));
    assert_eq!(
        sense["examples"][0]["translations"],
        json!(["一道大彩虹出现了。"])
    );
    let y = m.extract(
        "open",
        r#"<h1>open</h1><span class="def" lang="en">not shut</span>
        <span class="def" lang="es">abierto</span><p class="example" lang="en">The door is open.</p>
        <p class="example" lang="es">La puerta está abierta.</p>"#,
    )?;
    let sense = &y["entries"][0]["senses"][0];
    assert_eq!(sense["translations"], json!(["abierto"]));
    assert_eq!(
        sense["examples"][0]["translations"],
        json!(["La puerta está abierta."])
    );
    Ok(())
}

#[test]
fn mixed_language_pairs_restart_at_the_source_language() -> Result<()> {
    let m = model()?;
    let html = r#"<article lang="en-GB"><h1>light</h1>
        <p class="def">not heavy</p><p class="def" lang="es">ligero</p>
        <p class="def" lang="en-US">not dark</p>
        <p class="example">The room is light.</p>
        <span lang="es">La habitación está iluminada.</span>
        <span lang="fr">La pièce est lumineuse.</span>
        <p class="example">It is light outside.</p></article>"#;
    let y = m.extract("", html)?;
    let senses = &y["entries"][0]["senses"];
    assert_eq!(senses.as_array().unwrap().len(), 2);
    assert_eq!(senses[0]["translations"], json!(["ligero"]));
    assert_eq!(senses[1]["definition"], "not dark");
    assert_eq!(senses[1]["translations"], json!([]));
    assert_eq!(
        senses[1]["examples"],
        json!([
            {"text":"The room is light.","translations":["La habitación está iluminada.","La pièce est lumineuse."]},
            {"text":"It is light outside.","translations":[]}
        ])
    );
    assert_eq!(y["unattached"], json!([]));
    Ok(())
}

#[test]
fn isolated_translation_after_a_window_boundary() -> Result<()> {
    let m = model()?;
    let html = format!("<h1>open</h1><p class='def'>not closed</p>{}<p class='example'>It is open.</p><span class='translation'>Está abierto.</span><p class='example'>Keep it open.</p>",
                       "<p class='example'>The door is open.</p>".repeat(61));
    let y = m.extract("open", &html)?;
    let sense = &y["entries"][0]["senses"][0];
    assert_eq!(sense["translations"], json!([]));
    let examples = sense["examples"].as_array().unwrap();
    assert_eq!(examples.len(), 63);
    for (i, ex) in examples.iter().enumerate() {
        assert_eq!(
            ex["translations"],
            if i == 61 {
                json!(["Está abierto."])
            } else {
                json!([])
            }
        );
    }
    Ok(())
}

#[test]
fn unknown_classes_use_model_predictions_without_any_dictionary_hint() -> Result<()> {
    let m = Extractor::load("tests/fixtures/models/mono-5000.safetensors")?;
    let html = "<h1>bridge</h1><span class='def'>a structure to cross a river</span><span class='q41'>桥梁</span><span class='example'>We crossed the bridge.</span><span class='s34'>我们过了桥。</span><span class='example'>The bridge was closed.</span>";
    let y = m.extract("", html)?;
    let sense = &y["entries"][0]["senses"][0];
    assert_eq!(sense["translations"], json!(["桥梁"]));
    assert_eq!(
        sense["examples"][0]["translations"],
        json!(["我们过了桥。"])
    );
    assert_eq!(sense["examples"][1]["translations"], json!([]));
    let row: Row = serde_json::from_value(json!({"monolingual":true,"html":html,"family":"en"}))?;
    assert_eq!(m.predict(&row, false)?.0["entries"], y["entries"]);
    Ok(())
}

#[test]
fn repeated_field_classes_can_contain_a_bilingual_pair_and_a_plain_sense() -> Result<()> {
    let html = r#"<h1>rain</h1>
        <p class="def">water that falls from clouds</p><p class="def">雨水</p>
        <p class="example">The rain stopped.</p><p class="example">雨停了。</p>
        <p class="def">a large amount of something</p><p class="example">a rain of blows</p>"#;
    let y = model()?.extract("", html)?;
    let senses = &y["entries"][0]["senses"];
    assert_eq!(senses.as_array().unwrap().len(), 2);
    assert_eq!(senses[0]["translations"], json!(["雨水"]));
    assert_eq!(
        senses[0]["examples"],
        json!([{"text":"The rain stopped.","translations":["雨停了。"]}])
    );
    check_empty(&senses[1]);
    assert_eq!(senses[1]["examples"][0]["text"], "a rain of blows");
    Ok(())
}

#[test]
fn language_changes_across_separate_senses_do_not_create_translations() -> Result<()> {
    let html = r#"<h1>solo</h1>
        <section lang="en"><p class="def">a piece for one performer</p></section>
        <section lang="es"><p class="def">sin compañía</p></section>"#;
    let y = model()?.extract("", html)?;
    assert_eq!(y["entries"][0]["senses"].as_array().unwrap().len(), 2);
    check_empty(&y);
    Ok(())
}
