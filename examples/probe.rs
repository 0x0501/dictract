//! Paired stress test. Same text in each layout. Never pass the probes to training.
use anyhow::{ensure, Result};
use dictract::{validate, Label, Row};
use serde_json::json;
use std::{fs::File, io::Write};
// word | ipa | pos | main definition | translation | example | translation | collocation | second pos or "-" for same section | second definition | ...
const CASES: &str = r#"book|/bʊk/|noun|a set of pages bound together|书籍|The book fell off my desk.|书从我桌上掉下来了。|a library book|verb|to reserve a place for later|预订|We booked a room for Friday.|我们订了周五的房间。|book a flight
watch|/wɒtʃ/|verb|to look at something for a while|观看|Watch the sky tonight.|今晚看看天空。|watch television|noun|a small device that tells the time|手表|My watch stopped at noon.|我的表在中午停了。|wear a watch
bank|/bæŋk/|n.|a business that looks after money|银行|The bank closes at four.|银行四点关门。|a savings bank|-|the land beside a river|河岸|We climbed up the bank.|我们爬上了河岸。|a grassy bank
plant|/plɑːnt/|noun|a living thing that grows in soil|植物|My plant needs more sun.|我的植物需要更多阳光。|a garden plant|verb|to put a seed into the ground|播种|They planted beans in May.|他们五月种了豆子。|plant a tree
match|/mætʃ/|noun|a contest between two teams|比赛|Did they win the match?|他们赢了比赛吗？|a tennis match|-|a small stick for lighting a fire|火柴|I struck a match.|我划了一根火柴。|a box of matches
spring|/sprɪŋ/|noun|the season following winter|春天|Spring arrived early.|春天来得早。|early spring|-|a curved piece of metal that returns to its shape|弹簧|A spring broke inside the lock.|锁里有根弹簧断了。|a steel spring
light|/laɪt/|noun|energy that lets us see|光|The light hurt my eyes.|光刺痛了我的眼睛。|bright light|adjective|easy to lift or carry|轻的|My bag is quite light.|我的包很轻。|a light bag
order|/ˈɔːdə/|v.|to ask for food or goods|点餐或订购|I ordered soup.|我点了汤。|order a meal|noun|a command|命令|We waited for the order.|我们在等命令。|give an order
rest|/rest/|verb|to stop working for a while|休息|Let your eyes rest.|让眼睛休息一下。|rest briefly|noun|the remaining part|剩余部分|Save the rest for me.|剩下的留给我。|the rest of the day
charge|/tʃɑːdʒ/|verb|to ask someone to pay a price|收费|They charge by the hour.|他们按小时收费。|charge a fee|-|to put energy into a battery|充电|Have you charged your phone?|手机充好电了吗？|charge a battery
change|/tʃeɪndʒ/|noun|money in small coins|零钱|Do you have any change?|你有零钱吗？|loose change|verb|to become different|发生变化|The weather can change quickly.|天气可能变化很快。|change slowly
support|/səˈpɔːt/|verb|to hold something in place|支撑|Two posts support the roof.|两根柱子支撑着屋顶。|support a wall|-|to give someone encouragement|支持|Her friends supported her.|朋友们支持她。|strongly support"#;
fn main() -> Result<()> {
    let mut gold = File::create("data/v1/probe.jsonl")?;
    let mut raw = File::create("data/v1/probe-input.jsonl")?;
    for case in CASES.lines() {
        let s: Vec<_> = case.split('|').collect();
        ensure!(s.len() == 14, "bad fixture");
        for family in ["named", "opaque", "flat"] {
            let mut labels = vec![];
            let mut html = String::from("<article>");
            let mut add = |html: &mut String, role: &str, text: &str, parent: Option<usize>| {
                let (name, code) = match role {
                    "head" => ("headword", 1),
                    "ipa" => ("phonetic", 2),
                    "pos" => ("pos", 3),
                    "def" => ("definition", 4),
                    "zh" => ("translation", 5),
                    "ex" => ("example", 6),
                    "ex_zh" => ("example-cn", 7),
                    "coll" => ("collocations", 8),
                    _ => unreachable!(),
                };
                let id = labels.len();
                labels.push(Label {
                    id,
                    role: role.to_string(),
                    text: text.to_string(),
                    parent,
                });
                let class = if family == "named" {
                    name.to_string()
                } else {
                    format!("s{code:02}")
                };
                html.push_str(&format!(r#"<span class="{class}">{text}</span>"#));
                id
            };
            add(&mut html, "head", s[0], None);
            add(&mut html, "ipa", s[1], None);
            let mut pos = None;
            for start in [2, 8] {
                if s[start] != "-" {
                    pos = Some(add(&mut html, "pos", s[start], None));
                }
                if family != "flat" {
                    html.push_str("<section><div>");
                }
                let d = add(&mut html, "def", s[start + 1], pos);
                add(&mut html, "zh", s[start + 2], Some(d));
                if family == "flat" {
                    add(&mut html, "coll", s[start + 5], Some(d));
                } else {
                    html.push_str("<div>");
                }
                let ex = add(&mut html, "ex", s[start + 3], Some(d));
                add(&mut html, "ex_zh", s[start + 4], Some(ex));
                if family != "flat" {
                    html.push_str("</div>");
                    add(&mut html, "coll", s[start + 5], Some(d));
                    html.push_str("</div></section>");
                }
            }
            html.push_str("</article>");
            let row = Row {
                id: format!("{family}/{}", s[0]),
                family: family.into(),
                word: s[0].into(),
                html,
                labels,
            };
            validate(&row)?;
            writeln!(gold, "{}", serde_json::to_string(&row)?)?;
            writeln!(
                raw,
                "{}",
                json!({"id":row.id,"family":row.family,"word":row.word,"html":row.html})
            )?;
        }
    }
    Ok(())
}
