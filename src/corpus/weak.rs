use super::dom::Page;
use crate::{
    features::{han, is_pos, parent_kind, ROLES},
    Label,
};
use std::collections::HashMap;

pub fn kana(c: char) -> bool {
    matches!(c,'\u{3040}'..='\u{30ff}'|'\u{ff66}'..='\u{ff9f}')
}

/// A usage dictionary can group examples by headword without defining senses.
#[derive(Default)]
pub(super) struct UsageSection {
    bullet: Option<&'static str>,
    in_heading: bool,
}
impl UsageSection {
    pub fn role(&mut self, text: &str) -> Option<&'static str> {
        if text.starts_with('■') && text.chars().any(kana) {
            self.in_heading = true;
            self.bullet = None;
            return Some("head");
        }
        if text.starts_with('《') && text.ends_with('》') {
            self.in_heading = false;
            self.bullet = match text.replace(' ', "").as_str() {
                "《例文》" | "《用例》" => Some("ex"),
                "《慣用句》" => Some("idiom"),
                "《複合語》" => Some("phrase"),
                _ => None,
            };
            return self.bullet.map(|_| "ignore");
        }
        if text.starts_with('・') {
            return self.bullet;
        }
        if self.in_heading
            && (text.starts_with('［')
                || text.starts_with("（→")
                || text.contains('（') && text.contains('、'))
        {
            return Some("coll");
        }
        None
    }
}
pub fn pos(s: &str) -> bool {
    is_pos(s)
        || matches!(
            s.trim_matches(['[', ']', '(', ')', '【', '】', ' ', '.', '〈', '〉']),
            "m" | "f"
                | "tr"
                | "intr"
                | "s"
                | "interj"
                | "aux"
                | "det"
                | "num"
                | "pl"
                | "abbr"
                | "article"
                | "名"
                | "动"
                | "形"
                | "副"
                | "介"
                | "连"
                | "代"
                | "量"
                | "名詞"
                | "動詞"
                | "形容詞"
                | "副詞"
                | "助詞"
                | "sustantivo"
                | "verbo"
                | "adjetivo"
                | "adverbio"
                | "preposición"
                | "nom"
                | "substantiv"
        )
}

fn role(book: usize, word: &str, p: &Page, i: usize, last: &str) -> &'static str {
    let c = &p.context[i];
    let (k, a, g) = (c.key.as_str(), c.parent.as_str(), c.grand.as_str());
    let b = &p.blocks[i];
    let t = b.text.as_str();
    if !t.chars().any(char::is_alphabetic) && !t.eq_ignore_ascii_case(word) {
        return "ignore";
    }
    let s = t.to_lowercase();
    let equivalent = s == word;
    let is_pos = pos(&s);
    let cn = t.chars().any(han);
    let ipa = t.starts_with('/') && t.ends_with('/') && t.len() > 2;
    match book {
        1 => match k {
            "orth" if a == "h2_entry" => "head",
            "pron" => "ipa",
            "pos" => "pos",
            "def" => "def",
            "quote" => "ex",
            "lbl" if b.hint.contains("syntax") => "pattern",
            _ => "ignore",
        },
        2 => match k {
            _ if i == 0 || (i < 3 && t.starts_with('【')) => "head",
            "green" | "red" => "ignore",
            "blue" => "ex_zh",
            _ if t.chars().any(kana) && !cn
                || t.contains('～')
                || last == "ex_zh" && t.chars().any(kana) =>
            {
                "ex"
            }
            "black" if last != "head" => "ex",
            _ => "def",
        },
        5 => match k {
            "hwd" => "head",
            "pron" | "amevarpron" => "ipa",
            "pos" | "lm5pp_pos" if a != "ldoce_word_family" => "pos",
            "def" => "def",
            "cn_txt"
                if matches!(a, "english" | "example" | "exa" | "cexa1g1") || g == "example" =>
            {
                "ex_zh"
            }
            "cn_txt" if a == "def" || g == "def" => "zh",
            "example" | "english" | "exa" | "cexa1g1" => "ex",
            "propform" | "propformprep" | "grammaticalpattern" => "pattern",
            "colloc" | "collocation" => "coll",
            "phrvb" | "phrvbhwd" => "phrase",
            "idiom" => "idiom",
            _ => "ignore",
        },
        12 => match k {
            "hw" => "head",
            _ if is_pos => "pos",
            _ if ipa => "ipa",
            "#333333" if cn => "zh",
            "#333333" => "def",
            "p" if b.hint.contains("example") => "ex",
            "i" if a == "p" && cn => "ex_zh",
            "collocation" => "coll",
            _ => "ignore",
        },
        13 => match k {
            "z2h" => "head",
            "pxt" => "ipa",
            "xno" => "pos",
            "aw5" => "def",
            "cn_def" => "zh",
            "xv4" | "lmn" => "ex",
            "cn" if last == "ex" => "ex_zh",
            _ => "ignore",
        },
        17 => match k {
            "h" => "head",
            "pos" if a == "webtop-g" => "pos",
            "phon" => "ipa",
            "def" => "def",
            "x" => "ex",
            "idm" => "idiom",
            "pv" => "phrase",
            "cf" => "pattern",
            _ => "ignore",
        },
        20 => match k {
            "hw" => "head",
            "ph" => "ipa",
            "w" if (is_pos || s == "a.") && (a == "b" || a == "hg") => "pos",
            "se2" | "se4" if t.contains('|') && t.contains("Brit.") => "ipa",
            "se2" | "se4" => "def",
            "qt" => "ex",
            _ => "ignore",
        },
        22 => match k {
            "hw" | "hwso" => "head",
            "bl" => "phrase",
            "s_chunk" => "def",
            "ph" => "ipa",
            "pkso" if g == "s_caption" || g == "se" => "pos",
            "so_dn" | "s6" | "s3" => "def",
            "qt" => "ex",
            _ => "ignore",
        },
        25 | 27 => {
            if i == 0 {
                "head"
            } else if is_pos {
                "pos"
            } else if i == 1
                && p.blocks.len() > 2
                && p.blocks.get(2).is_some_and(|x| pos(&x.text.to_lowercase()))
            {
                "head"
            } else {
                "def"
            }
        }
        29 => match k {
            "div" if a == "section-caption" => "head",
            "esynop" if t.contains('/') => "ipa",
            "bodyi" if g == "esynop" || a == "esynop" => "pos",
            "p" if a.starts_with("sect") => "def",
            _ => "ignore",
        },
        32 => match k {
            "hw_txt" if a == "hw_d" => "head",
            "ure" => "head",
            "fl" if a != "hw_m" => "pos",
            "hpron_word" if a == "hw_d" => "ipa",
            "def_text" => "def",
            "mw_zh" if a == "vi_content" => "ex_zh",
            "mw_zh" if a == "def_text" => "zh",
            "vi_content" => "ex",
            "dro" => "phrase",
            _ => "ignore",
        },
        35 => match k {
            "entry" => "head",
            "pos-code" => "pos",
            "idiom_item" => "idiom",
            "exa" => "ex",
            "i" if is_pos || t.contains("verb") || t.contains("noun") => "pos",
            "html" | "hairline" if t.starts_with('(') && i < 5 => "ipa",
            "html" | "hairline" if t.len() > 3 => "def",
            _ => "ignore",
        },
        39 => match k {
            "h" => "head",
            "i" if a == "i-g" => "ipa",
            "z_p" => "pos",
            "d" => "def",
            "x" => "ex",
            "id" => "idiom",
            "pt" => "phrase",
            _ => "ignore",
        },
        42 => {
            if i == 0 {
                "head"
            } else if k == "b" && is_pos {
                "pos"
            } else if k == "b" {
                "def"
            } else if t.starts_with('【') {
                "pattern"
            } else if t.ends_with(['.', '?', '!']) {
                "ex"
            } else {
                "coll"
            }
        }
        43 => match k {
            "entry_title" => "head",
            "p" if a == "h3" => "def",
            "def-sentence-from" => "ex",
            "def-sentence-to" => "ex_zh",
            _ => "ignore",
        },
        46 => match k {
            "entry_name" => "head",
            "para" => "def",
            _ => "ignore",
        },
        51 => match k {
            "word" => "head",
            "cat-unit" | "sense-cat" if is_pos => "pos",
            "span" if a == "li" && g == "ncdata-sense-wrap" => {
                if i > 0
                    && p.blocks[i - 1].path.iter().rev().nth(1) == b.path.iter().rev().nth(1)
                    && last == "def"
                {
                    "zh"
                } else {
                    "def"
                }
            }
            "link" if a == "li" => "def",
            _ if a.contains("example") || g.contains("example") => {
                if last == "ex" && cn && !t.chars().any(kana) {
                    "ex_zh"
                } else {
                    "ex"
                }
            }
            _ => "ignore",
        },
        53 => match k {
            "entry_head" => "head",
            "bold" if is_pos => "pos",
            "p" if a == "info-cite" && last == "ex" => "ex_zh",
            "p" if a == "info-cite" => "ex",
            "p" if a == "li" => "def",
            _ => "ignore",
        },
        57 => match k {
            "h2" if a == "headword" => "head",
            "pron" => "ipa",
            "pos" => "pos",
            "odef" if !b.hint.contains("ext") => "def",
            "def" => "zh",
            "en" if a == "example" => "ex",
            "cn" if a == "example" => "ex_zh",
            _ => "ignore",
        },
        59 | 65 => "ignore",
        62 => match k {
            "j-honbun" => "def",
            "e-honbun" | "c-honbun" | "k-honbun" => "zh",
            "headerl" => "head",
            "meaning" if matches!(last, "def" | "zh") => "zh",
            "meaning" => "def",
            "dd" if a == "example" => "ex",
            "connect" => "pattern",
            _ => "ignore",
        },
        67 => {
            if i == 0 {
                "head"
            } else if t.starts_with('［') {
                "coll"
            } else if t.starts_with('・') {
                "ex"
            } else {
                "ignore"
            }
        }
        68 => {
            if i == 0 {
                "head"
            } else if t.starts_with("BS ") {
                "ignore"
            } else if i == 1 && !cn {
                "ipa"
            } else {
                "def"
            }
        }
        _ => {
            if equivalent && i < 3 {
                "head"
            } else if is_pos {
                "pos"
            } else if ipa {
                "ipa"
            } else {
                "ignore"
            }
        }
    }
}
pub fn annotate(book: usize, word: &str, p: &Page) -> Vec<Label> {
    let word = word.to_lowercase();
    let mut last = "";
    let mut prev = HashMap::new();
    let mut labels = Vec::with_capacity(p.blocks.len());
    let mut usage = UsageSection::default();
    for (i, b) in p.blocks.iter().enumerate() {
        let r = if book == 67 {
            usage.role(&b.text)
        } else {
            None
        }
        .unwrap_or_else(|| role(book, &word, p, i, last));
        let parent = parent_kind(r).and_then(|kind| prev.get(kind).copied());
        labels.push(Label {
            id: i,
            text: b.text.clone(),
            role: r.into(),
            parent,
        });
        if r != "ignore" {
            if r == "head" {
                prev.clear();
            }
            if matches!(r, "pos" | "def") {
                prev.remove("ex");
            }
            if r == "pos" {
                prev.remove("def");
            }
            last = r;
            prev.insert(r, i);
        }
    }
    labels
}
pub fn role_id(s: &str) -> u8 {
    ROLES.iter().position(|&v| v == s).unwrap_or(11) as u8
}
