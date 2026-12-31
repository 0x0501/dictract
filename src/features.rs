use scraper::{ElementRef, Html};

pub const VERSION: &str = "mdx-tiny-v1";
pub const ROLES: [&str; 12] = [
    "head", "ipa", "pos", "def", "zh", "ex", "ex_zh", "pattern", "coll", "phrase", "idiom",
    "ignore",
];

#[derive(Debug)]
pub struct Block {
    pub text: String,
    pub(crate) path: Vec<usize>,
    pub(crate) tag: String,
    pub(crate) hint: String,
    pub(crate) parent_hint: String,
}
struct Scan {
    blocks: Vec<Block>,
    audio: Vec<String>,
    next: usize,
}

pub(crate) fn norm(t: &str) -> String {
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) fn hint(el: ElementRef) -> String {
    let v = el.value();
    format!(
        "{} {} {} {}",
        v.name(),
        v.attr("class").unwrap_or(""),
        v.attr("lang").unwrap_or(""),
        v.attr("itemprop").unwrap_or("")
    )
    .to_lowercase()
    .split(|c: char| !c.is_alphanumeric())
    .filter(|s| !s.is_empty())
    .collect::<Vec<_>>()
    .join(" ")
}
impl Scan {
    fn push(&mut self, buf: &mut String, path: &[usize], tag: &str, own: &str, parent: &str) {
        let text = norm(buf);
        buf.clear();
        if !text.is_empty() {
            self.blocks.push(Block {
                text,
                path: path.to_vec(),
                tag: tag.into(),
                hint: own.into(),
                parent_hint: parent.into(),
            });
        }
    }
    fn walk(&mut self, el: ElementRef, path: &mut Vec<usize>, parent: &str) -> Result<(), String> {
        if path.len() > 128 || self.next >= 30000 || self.blocks.len() > 2048 {
            return Err("HTML exceeds demo limits".into());
        }
        let tag = el.value().name();
        if matches!(tag, "script" | "style" | "noscript" | "template" | "svg") {
            return Ok(());
        }
        for key in ["href", "src", "data-src", "data-audio"] {
            if let Some(v) = el.value().attr(key) {
                if v.starts_with("sound://")
                    || ((matches!(tag, "audio" | "source") || key == "data-audio") && !v.is_empty())
                {
                    self.audio.push(v.to_string());
                }
            }
        }
        if matches!(tag, "audio" | "source") {
            return Ok(());
        }
        let own = hint(el);
        path.push(self.next);
        self.next += 1;
        let mut buf = String::new();
        for ch in el.children() {
            if let Some(txt) = ch.value().as_text() {
                buf.push_str(txt);
                continue;
            }
            if let Some(c) = ElementRef::wrap(ch) {
                // Preserve simple inline emphasis inside a definition or example.
                if matches!(
                    c.value().name(),
                    "b" | "i" | "em" | "strong" | "u" | "sub" | "sup" | "mark"
                ) && c.value().attr("class").is_none()
                    && c.child_elements().next().is_none()
                    && (!buf.trim().is_empty()
                        || own.split_whitespace().any(|x| {
                            matches!(x, "def" | "ex" | "example" | "definition" | "sentence")
                        }))
                {
                    for t in c.text() {
                        buf.push_str(t)
                    }
                    continue;
                }
                self.push(&mut buf, path, tag, &own, parent);
                self.walk(c, path, &own)?;
            }
        }
        self.push(&mut buf, path, tag, &own, parent);
        path.pop();
        Ok(())
    }
}
pub fn scan(html: &str) -> Result<(Vec<Block>, Vec<String>), String> {
    if html.len() > 1_048_576 {
        return Err("expected one entry under 1 MiB".into());
    }
    if html.trim_start().starts_with("@@@LINK=") {
        return Err("resolve MDX redirect first".into());
    }
    let doc = Html::parse_fragment(html);
    let mut s = Scan {
        blocks: vec![],
        audio: vec![],
        next: 0,
    };
    s.walk(doc.root_element(), &mut Vec::new(), "")?;
    if s.blocks.len() > 2048 {
        return Err("too many text nodes".into());
    }
    if s.blocks.is_empty() {
        return Err("no text blocks".into());
    }
    Ok((s.blocks, s.audio))
}
pub(crate) fn han(c: char) -> bool {
    matches!(c,'\u{3400}'..='\u{9fff}'|'\u{20000}'..='\u{323af}')
}
pub(crate) fn is_pos(s: &str) -> bool {
    matches!(
        s.trim_matches(|c: char| matches!(c, '.' | '(' | ')' | '[' | ']' | ' ')),
        "n" | "v"
            | "vt"
            | "vi"
            | "noun"
            | "verb"
            | "adjective"
            | "adj"
            | "adverb"
            | "adv"
            | "preposition"
            | "prep"
            | "pron"
            | "pronoun"
            | "conj"
            | "conjunction"
            | "interjection"
            | "determiner"
            | "名词"
            | "动词"
            | "形容词"
            | "副词"
    )
}
// Hints are semantic groups. Never feed book ID, a raw path hash, or the target role to a classifier.
const HINTS: [&str; 13] = [
    "headword hwd hw lemma head h1 h2 word orth",
    "pron pronun pronunc ipa phon phonetic pronunciation",
    "pos part speech partofspeech grammatical",
    "definition def meaning gloss glossen explanation expl",
    "chn zh cn translation trans chinese zho",
    "example ex exa quote sentence quotation x usageexample",
    "pattern grampat gram patternbank construction grammar",
    "collocation collocations coll col cl",
    "phrasal pv phrase phrasalverb",
    "idiom idi idm",
    "en eng english",
    "label number num sensenum register level badge button",
    "sense meaning sn sensegroup",
];
fn cue(s: &str, row: &str) -> bool {
    row.split_whitespace()
        .any(|part| s.split_whitespace().any(|x| x == part))
}
pub(crate) fn common(a: &Block, b: &Block) -> usize {
    a.path
        .iter()
        .zip(&b.path)
        .take_while(|(x, y)| x == y)
        .count()
}
fn same_parent(a: &Block, b: &Block) -> bool {
    a.path.len() == b.path.len() && common(a, b) + 1 >= a.path.len()
}
pub fn features(word: &str, blocks: &[Block]) -> Vec<Vec<i32>> {
    let word = word.trim().to_lowercase();
    let mut base: Vec<Vec<i32>> = Vec::new();
    for (i, b) in blocks.iter().enumerate() {
        let s = b.text.to_lowercase();
        let n = s.chars().count().max(1);
        let count = |f: fn(char) -> bool| (s.chars().filter(|&c| f(c)).count() * 100 / n) as i32;
        let mut f = vec![
            (s == word) as i32,
            is_pos(&s) as i32,
            count(han),
            count(|c| c.is_ascii_alphabetic()),
            count(|c| c.is_ascii_digit()),
            count(|c| matches!(c, '\u{0250}'..='\u{02ff}')),
            (s.starts_with('/') && s.ends_with('/')) as i32,
            b.text.starts_with(|c: char| c.is_uppercase()) as i32,
            s.ends_with(['.', '?', '!', '。', '？', '！']) as i32,
            (s.contains("sb")
                || s.contains("sth")
                || s.contains("somebody")
                || s.contains("something")
                || s.contains('+')) as i32,
            s.contains(&word) as i32,
            n.min(500) as i32,
            s.split_whitespace().count().min(80) as i32,
            b.path.len() as i32,
            i.min(8) as i32,
            (i * 10 / blocks.len()) as i32,
            matches!(b.tag.as_str(), "a" | "button" | "sup") as i32,
            matches!(b.tag.as_str(), "i" | "em" | "b" | "strong") as i32,
        ];
        for h in [&b.hint, &b.parent_hint] {
            for row in HINTS {
                f.push(cue(h, row) as i32);
            }
        }
        base.push(f);
    }
    base.iter()
        .enumerate()
        .map(|(i, x)| {
            let mut z = x.clone();
            for j in [i.wrapping_sub(1), i + 1] {
                if let Some(neighbor) = base.get(j) {
                    for k in [0, 1, 2, 7, 8, 11, 21, 23] {
                        z.push(neighbor[k]);
                    }
                    z.push(same_parent(&blocks[i], &blocks[j]) as i32);
                } else {
                    z.extend([-1; 9])
                }
            }
            z
        })
        .collect()
}
pub fn parent_kind(role: &str) -> Option<&'static str> {
    match role {
        "def" => Some("pos"),
        "zh" | "ex" | "pattern" | "coll" => Some("def"),
        "ex_zh" => Some("ex"),
        _ => None,
    }
}
pub fn candidates(i: usize, roles: &[String]) -> Vec<usize> {
    let Some(kind) = parent_kind(&roles[i]) else {
        return vec![];
    };
    let mut ids: Vec<usize> = roles
        .iter()
        .enumerate()
        .filter(|(_, r)| r.as_str() == kind)
        .map(|(j, _)| j)
        .collect();
    ids.sort_by_key(|&j| (i.abs_diff(j), j > i));
    ids.truncate(8);
    ids
}
pub fn pair(i: usize, j: usize, b: &[Block], r: &[String]) -> Vec<i32> {
    let k = common(&b[i], &b[j]);
    let between = &r[i.min(j) + 1..i.max(j)];
    let mut f = vec![
        (i > j) as i32,
        i.abs_diff(j).min(100) as i32,
        same_parent(&b[i], &b[j]) as i32,
        (b[i].path.len() - k) as i32,
        (b[j].path.len() - k) as i32,
        k as i32,
        (r[i] == "ex_zh") as i32,
        (r[i] == "def") as i32,
    ];
    for t in ["def", "pos", "ex", "zh", "ex_zh"] {
        f.push(between.iter().filter(|x| x.as_str() == t).count().min(4) as i32);
    }
    f
}
