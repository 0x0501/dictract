//! Separate synthetic spot check with independently written contents and a shared new layout.
use anyhow::Result;
use dictract::{validate, Label, Row};
use std::{fs::File, io::Write};

const SAMPLE: &str = r#"bridge|/brɪdʒ/|n.|a structure for crossing a gap|桥梁|A bridge connects the two villages.|一座桥连接着这两个村庄。|cross a bridge
borrow|/ˈbɒrəʊ/|v.|to use something and give it back later|借用|May I borrow your pen?|我可以借你的笔吗？|borrow money
cold|/kəʊld/|adj.|having a low temperature|冷的|The floor felt cold.|地板摸起来很凉。|cold water|noun|a mild illness affecting the nose and throat|感冒|Tom has a cold.|汤姆感冒了。|catch a cold
drop|/drɒp/|verb|to let something fall|使落下|She dropped the key.|她掉了钥匙。|drop a coin|noun|a tiny amount of liquid|滴|A drop landed on my nose.|一滴水落在我的鼻子上。|a drop of rain
quiet|/ˈkwaɪət/|adjective|making very little noise|安静的|Please be quiet.|请安静。|a quiet street
turn|/tɜːn/|verb|to move in another direction|转弯|Turn left here.|在这里左转。|turn sharply|noun|the chance to do something in sequence|轮到的机会|It's your turn now.|现在轮到你了。|take turns
repair|/rɪˈpeə/|verb|to fix something broken|修理|He repaired my bike.|他修好了我的自行车。|repair a roof
key|/kiː/|noun|an object that opens a lock|钥匙|Where is my key?|我的钥匙在哪里？|a spare key|adjective|very important|关键的|Cost is a key factor.|费用是一个关键因素。|a key role"#;
fn main() -> Result<()> {
    let mut f = File::create("data/v1/extra.jsonl")?;
    for entry in SAMPLE.lines() {
        let s: Vec<&str> = entry.split('|').collect();
        let mut labels = Vec::new();
        let mut html = "<main><header>".to_owned();
        let mut put =
            |html: &mut String, tag: &str, role: &str, text: &str, parent: Option<usize>| {
                let id = labels.len();
                labels.push(Label {
                    id,
                    text: text.to_string(),
                    role: role.into(),
                    parent,
                });
                html.push_str(&format!("<{tag}>{text}</{tag}>"));
                id
            };
        put(&mut html, "strong", "head", s[0], None);
        put(&mut html, "small", "ipa", s[1], None);
        html.push_str("</header>");
        for sense in s[2..].as_chunks::<6>().0 {
            html.push_str("<section>");
            let p = put(&mut html, "em", "pos", sense[0], None);
            html.push_str("<dl>");
            let d = put(&mut html, "dt", "def", sense[1], Some(p));
            put(&mut html, "dd", "zh", sense[2], Some(d));
            html.push_str("</dl><blockquote>");
            let ex = put(&mut html, "p", "ex", sense[3], Some(d));
            put(&mut html, "p", "ex_zh", sense[4], Some(ex));
            html.push_str("</blockquote>");
            put(&mut html, "aside", "coll", sense[5], Some(d));
            html.push_str("</section>");
        }
        html.push_str("</main>");
        let r = Row {
            id: format!("extra/{}", s[0]),
            family: "extra".into(),
            word: s[0].into(),
            html,
            labels,
        };
        validate(&r)?;
        writeln!(f, "{}", serde_json::to_string(&r)?)?;
    }
    Ok(())
}
