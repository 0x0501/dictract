use crate::features::{hint, norm, Block};
use scraper::{ElementRef, Html};

#[derive(Default)]
pub(crate) struct Page {
    pub blocks: Vec<Block>,
    pub audio: Vec<String>,
    pub context: Vec<Context>,
}
pub(crate) struct Context {
    pub key: String,
    pub parent: String,
    pub grand: String,
    pub path: [u16; 4],
    // Keep the language separate from class tokens for decoding. The original
    // feature vector still includes both, for checkpoint compatibility.
    pub lang: Option<String>,
    pub target_class: bool,
}
fn key(el: ElementRef) -> String {
    let v = el.value();
    v.attr("class")
        .and_then(|s| s.split_whitespace().next())
        .or_else(|| v.attr("color"))
        .or_else(|| v.attr("itemprop"))
        .unwrap_or(v.name())
        .to_ascii_lowercase()
}
fn localized_field(key: &str) -> bool {
    matches!(
        key,
        "imi"
            | "goshaku"
            | "意味"
            | "語義"
            | "語釈"
            | "释义"
            | "釋義"
            | "definición"
            | "définition"
            | "reibun"
            | "yourei"
            | "例文"
            | "用例"
            | "例句"
            | "ejemplo"
            | "exemple"
            | "译文"
            | "譯文"
            | "訳文"
    )
}
fn inline(el: ElementRef, buf: &mut String, depth: usize) {
    if depth > 96 {
        for t in el.text() {
            buf.push_str(t)
        }
        return;
    }
    for ch in el.children() {
        if let Some(t) = ch.value().as_text() {
            buf.push_str(t)
        } else if let Some(c) = ElementRef::wrap(ch) {
            match c.value().name() {
                "script" | "style" | "rt" | "rp" | "noscript" | "template" | "svg" => {}
                "br" => buf.push(' '),
                _ => inline(c, buf, depth + 1),
            }
        }
    }
}
fn hash(s: &str) -> u16 {
    (s.bytes()
        .fold(2166136261u32, |a, b| (a ^ b as u32).wrapping_mul(16777619))
        % 2047
        + 1) as u16
}
struct Frame {
    name: String,
    hint: String,
    dom: u16,
    tag: String,
    lang: Option<String>,
    target_class: bool,
}
#[derive(Default)]
struct Walker {
    page: Page,
    frames: Vec<Frame>,
    path: Vec<usize>,
    next: usize,
}
impl Walker {
    fn push(&mut self, buf: &mut String) {
        if buf.trim().is_empty() {
            buf.clear();
            return;
        }
        let len = self.frames.len();
        let frame = &self.frames[len - 1];
        let prev = self.frames.get(len.wrapping_sub(2));
        let mut path = [0; 4];
        for (slot, f) in path.iter_mut().zip(self.frames.iter().rev()) {
            *slot = f.dom;
        }
        // Literal separators and MDict style tokens occur in older exports.
        if frame.tag == "b" && self.page.blocks.is_empty() {
            if let Some((word, tail)) = buf.split_once(' ') {
                if let Some((pos, definition)) = tail.split_once(' ') {
                    if pos.ends_with('.') && super::weak::pos(pos) && !definition.trim().is_empty()
                    {
                        *buf = format!("{word}\n\n{pos}\n\n{definition}");
                    }
                }
            }
        }
        let cleaned = buf
            .replace("\\n", "\n")
            .replace("\x601\x60", "")
            .replace("\x602\x60", "");
        for part in cleaned.split("\n\n") {
            let mut text = norm(part);
            if frame.name == "hw" {
                text.truncate(text.trim_end_matches([',', '，']).len());
            }
            if text.is_empty() {
                continue;
            }
            self.page.blocks.push(Block {
                text,
                path: self.path.clone(),
                tag: frame.tag.clone(),
                hint: frame.hint.clone(),
                parent_hint: prev.map(|f| f.hint.clone()).unwrap_or_default(),
            });
            self.page.context.push(Context {
                lang: frame.lang.clone(),
                target_class: frame.target_class,
                key: frame.name.clone(),
                parent: prev.map(|f| f.name.clone()).unwrap_or_default(),
                grand: self
                    .frames
                    .get(len.wrapping_sub(3))
                    .map(|f| f.name.clone())
                    .unwrap_or_default(),
                path,
            });
        }
        buf.clear();
    }
    fn walk(&mut self, el: ElementRef) {
        let tag = el.value().name();
        if matches!(
            tag,
            "script"
                | "style"
                | "svg"
                | "rt"
                | "rp"
                | "noscript"
                | "template"
                | "audio"
                | "source"
                | "img"
                | "br"
                | "hr"
                | "input"
                | "meta"
                | "link"
        ) {
            return;
        }
        let k = key(el);
        let mut own = hint(el);
        if el.value().attr("id") == Some("EXAMPLE") {
            own.push_str(" example")
        }
        let lang = el
            .value()
            .attr("lang")
            .or_else(|| el.value().attr("xml:lang"))
            .map(|s| s.split('-').next().unwrap_or_default().to_ascii_lowercase())
            .or_else(|| self.frames.last().and_then(|f| f.lang.clone()));
        let target_class = el
            .value()
            .attr("class")
            .unwrap_or_default()
            .split(|c: char| !c.is_alphanumeric())
            .any(|s| s.eq_ignore_ascii_case("zh") || s.eq_ignore_ascii_case("cn"));
        self.frames.push(Frame {
            lang,
            target_class,
            name: k.clone(),
            hint: own,
            tag: tag.into(),
            dom: hash(&format!("{tag}.{k}")),
        });
        self.path.push(self.next);
        self.next += 1;
        let mut buf = String::new();
        let parent = self
            .frames
            .get(self.frames.len().wrapping_sub(2))
            .map(|f| f.name.as_str())
            .unwrap_or_default();
        let join = localized_field(&k)
            || matches!(
                k.as_str(),
                "cw" | "dg"
                    | "ety"
                    | "ranks"
                    | "j-honbun"
                    | "e-honbun"
                    | "c-honbun"
                    | "k-honbun"
                    | "bl"
                    | "s_chunk"
            )
            || matches!(
                k.as_str(),
                "def"
                    | "definition"
                    | "meaning"
                    | "gloss"
                    | "quote"
                    | "sentence"
                    | "ex"
                    | "exa"
                    | "example"
                    | "example-cn"
                    | "hwd"
                    | "hw"
                    | "hw_txt"
                    | "ph"
                    | "pron"
                    | "amevarpron"
                    | "hpron_word"
                    | "vi_content"
                    | "def_text"
                    | "english"
                    | "aw5"
                    | "cn_def"
                    | "cn_txt"
                    | "mw_zh"
                    | "qt"
                    | "xv4"
                    | "lmn"
                    | "x"
                    | "d"
                    | "para"
                    | "odef"
                    | "en"
                    | "cn"
                    | "se2"
                    | "se4"
                    | "s6"
                    | "so_dn"
                    | "translation"
                    | "entry_head"
                    | "type-syntax"
                    | "def-sentence-from"
                    | "def-sentence-to"
                    | "lbl"
                    | "headerl"
                    | "connect"
                    | "idiom"
                    | "collocation"
            )
            || (tag == "p"
                && matches!(
                    parent,
                    "info-cite" | "li" | "sect1" | "sect2" | "sect3" | "h3"
                ))
            || (tag == "dd" && parent == "example")
            || (tag == "span" && k == "entry");
        let mac = tag == "font" && k == "#333333";
        let example_p = tag == "p" && el.value().attr("id") == Some("EXAMPLE");
        if self.path.len() >= 96 {
            inline(el, &mut buf, 0);
        } else {
            for ch in el.children() {
                if let Some(t) = ch.value().as_text() {
                    if mac && t.chars().any(crate::features::han) {
                        self.push(&mut buf);
                    }
                    buf.push_str(t);
                    continue;
                }
                let Some(c) = ElementRef::wrap(ch) else {
                    continue;
                };
                let child = c.value().name();
                let ck = key(c);
                if matches!(
                    child,
                    "script" | "style" | "noscript" | "rt" | "rp" | "svg" | "template" | "img"
                ) {
                    continue;
                }
                if matches!(
                    ck.as_str(),
                    "ninheader" | "pareninheader" | "ls" | "hyp" | "syllable-bullet"
                ) && join
                {
                    continue;
                }
                if (k == "so_dn" && matches!(child, "n" | "d")) || (k == "s6" && child == "d") {
                    continue;
                }
                let boundary = localized_field(&ck)
                    || matches!(
                        ck.as_str(),
                        "english"
                            | "mw_zh"
                            | "cn_txt"
                            | "translation"
                            | "zh"
                            | "cn"
                            | "ex_zh"
                            | "example-cn"
                            | "ex-zh"
                            | "def"
                            | "definition"
                            | "vi_content"
                            | "example"
                            | "ex"
                            | "x"
                            | "pos"
                            | "sense"
                            | "idiom"
                            | "pattern"
                            | "collocation"
                    )
                    || matches!(
                        child,
                        "br" | "hr"
                            | "p"
                            | "li"
                            | "tr"
                            | "dd"
                            | "dt"
                            | "ol"
                            | "ul"
                            | "section"
                            | "table"
                    );
                if (join && !boundary)
                    || (mac && child == "a")
                    || (example_p && child != "i" && child != "br")
                    || (matches!(child, "strong" | "em" | "b" | "u" | "mark")
                        && c.value().attr("class").is_none()
                        && !buf.trim().is_empty()
                        && c.child_elements().next().is_none())
                {
                    inline(c, &mut buf, 0);
                } else {
                    self.push(&mut buf);
                    self.walk(c);
                }
            }
        }
        self.push(&mut buf);
        self.path.pop();
        self.frames.pop();
    }
}
pub(crate) fn parse(html: &str) -> Page {
    let tree = Html::parse_fragment(html);
    let mut scan = Walker::default();
    for el in tree.root_element().descendent_elements() {
        let v = el.value();
        for attr in ["href", "src", "data-src", "data-audio"] {
            if let Some(s) = v.attr(attr) {
                if s.starts_with("sound://")
                    || (!s.is_empty()
                        && (attr == "data-audio" || matches!(v.name(), "audio" | "source")))
                {
                    scan.page.audio.push(s.to_owned())
                }
            }
        }
    }
    scan.walk(tree.root_element());
    scan.page
}
