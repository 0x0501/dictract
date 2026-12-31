//! Per-field decoding for monolingual, bilingual and mixed entries.
//! Never consult source IDs, annotated records or template-specific label functions.
use super::{
    dom::Page,
    weak::{kana, pos, UsageSection},
    Node, WINDOW,
};
use crate::{
    features::{han, Block, ROLES},
    net::{Batch, Net},
};
use anyhow::Result;
use candle_nn::ops;

fn token(hint: &str, names: &[&str]) -> bool {
    hint.split_whitespace().any(|s| names.contains(&s))
}
fn part(s: &str) -> bool {
    pos(s)
        || matches!(
            s,
            "n.pr."
                | "abbreviation"
                | "phrasal verb"
                | "auxiliary verb"
                | "modal verb"
                | "proper noun"
                | "verbe"
                | "adjectif"
                | "adverbe"
                | "形容動詞"
                | "自動詞"
                | "他動詞"
                | "助動詞"
                | "接続詞"
        )
}

fn different_languages(page: &Page, a: usize, b: usize) -> bool {
    matches!(
        (&page.context[a].lang, &page.context[b].lang),
        (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() && a != b
    )
}

fn language_change(page: &Page, i: usize) -> bool {
    i > 0 && different_languages(page, i - 1, i)
}

// Compare each member of a parallel group with its source. Comparing only
// consecutive languages would turn the return to English into a translation.
fn parallel_language(page: &Page, source: usize, i: usize) -> bool {
    let a = &page.blocks[source].path;
    let b = &page.blocks[i].path;
    different_languages(page, source, i)
        && (a.split_last().map(|(_, p)| p) == b.split_last().map(|(_, p)| p) || b.starts_with(a))
}

#[derive(PartialEq, Eq)]
enum Script {
    Kana,
    Han,
    Hangul,
    Other,
}
fn script(s: &str) -> Script {
    if s.chars().any(|c| kana(c) && c.is_alphabetic()) {
        Script::Kana
    } else if s.chars().any(|ch| matches!(ch, '가'..='힣')) {
        Script::Hangul
    } else if s.chars().any(han) {
        Script::Han
    } else {
        Script::Other
    }
}
fn distinct_scripts(a: &Block, b: &Block) -> bool {
    let pair = (script(&a.text), script(&b.text));
    pair.0 != pair.1
        && !matches!(
            pair,
            (Script::Kana, Script::Han) | (Script::Han, Script::Kana)
        )
}

fn explicit(
    page: &Page,
    i: usize,
    word: &str,
    prior: &[String],
    predicted: &str,
    source: Option<usize>,
) -> Option<&'static str> {
    let blocks = &page.blocks;
    let b = &blocks[i];
    let t = b.text.trim();
    let lower = t.to_lowercase();
    let own = |names: &[&str]| token(&b.hint, names);
    let parent = |names: &[&str]| token(&b.parent_hint, names);
    let tag = b.tag.as_str();
    let prev = i.checked_sub(1).map(|j| &blocks[j]);
    let same = lower == word;
    let mut r = None;
    if own(&[
        "headword",
        "lemma",
        "hwd",
        "hw",
        "orth",
        "見出し",
        "見出し語",
        "midashi",
    ]) && (i < 5 || same)
        || same && (i == 0 || matches!(tag, "h" | "h1" | "h2" | "h3"))
    {
        return Some("head");
    }
    if matches!(tag, "button" | "sup")
        || own(&[
            "button",
            "btn",
            "separator",
            "wrap",
            "prefix",
            "number",
            "sensenum",
            "menu",
            "inflection",
            "register",
            "badge",
            "navigation",
            "copyright",
            "seealso",
            "topic",
            "origin",
            "etymology",
            "xref",
            "synonyms",
            "synonym",
            "heading",
        ])
        || parent(&[
            "btn",
            "button",
            "menu",
            "navigation",
            "seealso",
            "origin",
            "etymology",
            "topics",
            "xref",
            "inflection",
        ])
        || lower.starts_with("see also")
        || lower.starts_with("参见：")
        || lower.starts_with("jump to ")
        || lower.starts_with("check pronunciation")
        || !t.chars().any(char::is_alphabetic) && !same
    {
        return Some("ignore");
    }
    if !own(&["example", "ex", "def", "definition", "headword"])
        && matches!(
            lower.as_str(),
            "countable"
                | "uncountable"
                | "countable, uncountable"
                | "singular"
                | "plural"
                | "usually passive"
                | "transitive"
                | "intransitive"
                | "informal"
                | "formal"
                | "literary"
                | "archaic"
                | "bre"
                | "ame"
                | "name"
                | "idioms"
                | "synonyms"
                | "extra examples"
                | "word origin"
        )
    {
        return Some("ignore");
    }
    // In plain-text glossaries an accented spelling may intervene between the lookup key and POS.
    if i == 1
        && prior[0] == "head"
        && !t.contains(' ')
        && blocks.get(2).is_some_and(|v| part(&v.text.to_lowercase()))
        && !own(&["ipa", "phon", "pron"])
        && !t.starts_with('/')
        && !t.chars().any(|c| matches!(c, '\u{0250}'..='\u{02ff}'))
        && (same || tag == "html")
    {
        return Some("head");
    }
    if own(&["syntax"]) && t.starts_with('[') {
        return Some("pattern");
    }
    if own(&["pos", "partofspeech", "hinshi", "品詞", "词性", "詞性"])
        || (part(&lower)
            && !same
            && t.chars().count() <= 14
            && !own(&["def", "example", "ex", "translation", "zh"]))
    {
        return Some(
            if prev.is_some_and(|b| b.text.eq_ignore_ascii_case(t))
                && prior.last().is_some_and(|s| s == "pos")
            {
                "ignore"
            } else {
                "pos"
            },
        );
    }
    if parent(&["pron", "pronunciation", "phon", "ipa"])
        && matches!(
            lower.as_str(),
            "bre" | "name" | "ame" | "uk" | "us" | "british" | "american"
        )
    {
        return Some("ignore");
    }
    if own(&[
        "ipa",
        "phon",
        "phonetic",
        "pronunciation",
        "reading",
        "yomi",
        "ふりがな",
        "読み",
        "読み方",
        "pinyin",
    ]) || (t.starts_with('/') && t.ends_with('/') && t.len() > 2)
        || (tag == "i"
            && prev.is_some_and(|b| b.text == "/")
            && blocks
                .get(i + 1)
                .is_some_and(|b| b.text == "/" || b.text == ";"))
    {
        return Some("ipa");
    }
    if own(&["idiom", "idm", "idiomatic"]) || (tag == "id" && parent(&["id"])) {
        return Some("idiom");
    }
    if own(&["pv", "phrasalverb", "phrase", "phrasal"]) || tag == "pt" && parent(&["pt"]) {
        return Some("phrase");
    }
    if own(&["collocation", "colloc", "coll"]) {
        return Some("coll");
    }
    if own(&["pattern", "grammaticalpattern", "construction", "grampat"]) {
        return Some("pattern");
    }
    if (lower.split_whitespace().any(|w| {
        matches!(
            w,
            "sb" | "sth" | "somebody" | "something" | "somebody/something"
        )
    })) && t.len() < 80
        && !t.ends_with(['.', '?', '!'])
        && !own(&["ex", "example", "def", "odef", "definition", "x"])
        && (own(&["cf", "grammar"])
            || blocks
                .get(i + 1)
                .is_some_and(|b| token(&b.hint, &["def", "definition", "d"])))
    {
        return Some("pattern");
    }
    let target = page.context[i].target_class;
    let translated = own(&["translation", "trans", "translated", "訳文", "译文", "譯文"]);
    let last = prior.last().map(String::as_str);
    let source_role = source.map(|j| prior[j].as_str());
    let other_language = source.is_some_and(|j| parallel_language(page, j, i));
    let target_pair = target && source.is_some_and(|j| script(&blocks[j].text) != script(t));
    if (matches!(page.context[i].key.as_str(), "zh" | "cn") && target_pair)
        || (other_language
            && matches!(
                page.context[i].key.as_str(),
                "span" | "div" | "p" | "small" | "dd" | "li"
            ))
    {
        match source_role {
            Some("ex") => return Some("ex_zh"),
            Some("def") => return Some("zh"),
            _ => {}
        }
    }
    if own(&[
        "sentence",
        "example",
        "ex",
        "quote",
        "quotation",
        "exa",
        "reibun",
        "yourei",
        "例文",
        "用例",
        "例句",
        "ejemplo",
        "exemple",
    ]) || (own(&["x"]) && parent(&["x", "examples", "example"]))
    {
        // Some dictionaries reuse the source class for both halves of a
        // pair. A translated definition can establish the same direction
        // for the immediately following example.
        let parallel = last == Some("ex")
            && distinct_scripts(&blocks[i - 1], b)
            && (predicted == "ex_zh"
                || (i >= 3
                    && prior[i - 2] == "zh"
                    && prior[i - 3] == "def"
                    && script(&blocks[i - 3].text) == script(&blocks[i - 1].text)
                    && script(&blocks[i - 2].text) == script(t)));
        let paired = source_role == Some("ex") && (other_language || target_pair || parallel);
        return Some(if translated || own(&["to"]) || paired {
            "ex_zh"
        } else {
            "ex"
        });
    }
    if translated {
        return Some(
            if parent(&["example", "ex"])
                || source_role == Some("ex") && !own(&["def", "definition"])
            {
                "ex_zh"
            } else {
                "zh"
            },
        );
    }
    if own(&[
        "definition",
        "meaning",
        "gloss",
        "explanation",
        "def",
        "imi",
        "goshaku",
        "意味",
        "語釈",
        "語義",
        "释义",
        "釋義",
        "definición",
        "définition",
    ]) || (tag == "d" && !parent(&["q", "date", "time"]) && t.chars().count() > 4)
        || (tag == "p" && parent(&["h2", "h3", "h4"]) && !own(&["label"]))
    {
        // Some bilingual layouts use "def" for the translation following an
        // original definition. A "def" alone is valid, including in Japanese.
        // In a multilingual list the first translation can disambiguate
        // two related scripts (e.g. Japanese, then English, then Chinese).
        let translated_gloss = predicted == "zh"
            && (target
                || source.is_some_and(|j| {
                    prior[j] == "def"
                        && (distinct_scripts(&blocks[j], b)
                            || (last == Some("zh")
                                && page.context[i - 1].key == page.context[i].key
                                && distinct_scripts(&blocks[i - 1], b)
                                && script(&blocks[j].text) != script(t)))
                }));
        let original = own(&["def"]) && prev.is_some_and(|p| token(&p.hint, &["odef"]));
        if matches!(last, Some("def" | "zh"))
            && (source_role == Some("def") && other_language || original || translated_gloss)
        {
            return Some("zh");
        }
        return Some("def");
    }
    if matches!(tag, "q" | "blockquote") && matches!(last, Some("def" | "ex" | "zh")) {
        return Some("ex");
    }
    // Plain text Japanese entries often put the kana reading between the
    // kanji title and a part of speech or Japanese gloss, without a class.
    if last == Some("head")
        && prev.is_some_and(|a| a.text.chars().any(han))
        && t.chars().all(|c| kana(c) && c.is_alphabetic())
        && blocks
            .get(i + 1)
            .is_some_and(|next| part(&next.text) || script(&next.text) == Script::Kana)
        && matches!(tag, "html" | "span" | "div" | "p" | "small")
        && !language_change(page, i)
    {
        return Some("ipa");
    }
    if i > 0
        && prior[i - 1] == "pos"
        && matches!(predicted, "zh" | "ex" | "ex_zh")
        && t.chars().any(han)
    {
        return Some("def");
    }
    if t.starts_with('《') && t.ends_with('》') && t.chars().count() <= 10 {
        return Some("ignore");
    }
    if t.chars().any(kana) {
        if t.starts_with('・') {
            r = Some("ex")
        }
        if (t.starts_with('［') && t.contains('］') && t.contains('（'))
            || (t.starts_with('（') && t.contains('）') && t.contains('、'))
        {
            r = Some("coll")
        }
    }
    if (t.starts_with('[') || t.starts_with('('))
        && (t.ends_with(']') || t.ends_with(')'))
        && !t.chars().any(han)
        && predicted == "def"
        && t.len() < 18
    {
        r = Some("ignore")
    }
    r
}

// A complete same-script sentence using the lemma after a sense is evidence
// for an example. A script match by itself cannot establish a language.
fn usage_example(page: &Page, i: usize, word: &str, previous: &str) -> bool {
    let b = &page.blocks[i];
    if !matches!(previous, "def" | "ex")
        || page.context[i].target_class
        || language_change(page, i)
        || !b.text.ends_with(['。', '！', '？', '!', '?', '.'])
        || word.is_empty()
        || !matches!(b.tag.as_str(), "span" | "p" | "div" | "dd" | "li" | "small")
    {
        return false;
    }
    let writing = script(&b.text);
    // Include inflected uses of Japanese verbs and adjectives. Require a
    // kanji stem, as a single kana is too ambiguous on its own.
    let stem = word.trim_end_matches(kana);
    let uses_lemma = b.text.contains(word)
        || (writing == Script::Kana && stem.chars().any(han) && b.text.contains(stem));
    matches!(writing, Script::Kana | Script::Han)
        && uses_lemma
        && writing == script(&page.blocks[i - 1].text)
        && word.chars().any(|c| kana(c) || han(c))
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Decision {
    pub markup_override: bool,
    pub rechecked: bool,
    pub translation_changed: bool,
}

// The model was also trained with the DOM embeddings masked. For an
// ambiguous same-script pair, pool both predictions before choosing a
// parent. A script match alone never vetoes a translation.
fn needs_recheck(page: &Page, i: usize, roles: &[String], prob: &[Vec<f32>]) -> bool {
    const CONFIDENT: f32 = 0.90;
    let role = roles[i].as_str();
    if !matches!(role, "zh" | "ex_zh")
        || i == 0
        || !matches!(roles[i - 1].as_str(), "def" | "ex")
        || page.context[i].target_class
        || language_change(page, i)
    {
        return false;
    }
    // Repeated parallel fields support each other even across a window
    // boundary. An intervening caption or footnote is not a source pair.
    let k = super::weak::role_id(role) as usize;
    let same_layout = |j: usize| page.context[i].path == page.context[j].path;
    let mut nearby = i.saturating_sub(8)..(i + 9).min(roles.len());
    prob[i][k] < CONFIDENT
        && !nearby.any(|j| same_layout(j) && prob[j][k] >= CONFIDENT)
        && script(&page.blocks[i - 1].text) == script(&page.blocks[i].text)
}

fn pool_roles(full: &[f32], masked: &[f32]) -> (&'static str, f32) {
    let mut scores = ROLES
        .iter()
        .enumerate()
        .map(|(k, &role)| (role, (full[k] + masked[k]) * 0.5));
    let translated = |r: &str| matches!(r, "zh" | "ex_zh");
    let mass: f32 = scores
        .clone()
        .filter(|(r, _)| translated(r))
        .map(|(_, p)| p)
        .sum();
    // Choose whether there is a translation first, then its most likely role.
    let best = scores
        .clone()
        .filter(|(r, _)| translated(r) == (mass > 0.5))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("both role groups are nonempty");
    // A weak replacement sense would absorb the following examples. Keep
    // the text for review instead of creating a new parent on disagreement.
    if mass <= 0.5 && best.1 < crate::WEAK_ROLE {
        return scores
            .find(|(role, _)| *role == "ignore")
            .expect("ignore role exists");
    }
    best
}

pub(crate) fn constrain(
    page: &Page,
    word: &str,
    roles: &mut [String],
    prob: &[Vec<f32>],
    scores: &mut [f32],
    verifier: Option<(&Net, &[Node])>,
) -> Result<Vec<Decision>> {
    let blocks = &page.blocks;
    let mut decisions = vec![Decision::default(); blocks.len()];
    let word = word.trim().to_lowercase();
    let mut usage = UsageSection::default();
    let mut source = None;
    let mut window = None;
    let mut masked = Vec::new();
    for i in 0..blocks.len() {
        let text = &blocks[i].text;
        let mut correction = usage
            .role(text)
            .or_else(|| explicit(page, i, &word, &roles[..i], &roles[i], source));
        if correction.is_none()
            && i > 0
            && matches!(roles[i].as_str(), "zh" | "ex_zh" | "def" | "ignore")
            && usage_example(page, i, &word, &roles[i - 1])
        {
            correction = Some("ex");
        }
        if let Some(role) = correction {
            if role != roles[i] {
                decisions[i].markup_override = true;
                roles[i] = role.into();
                if let Some(k) = ROLES.iter().position(|&s| s == role) {
                    scores[i] = prob[i][k]
                }
            }
        } else if let Some((net, nodes)) = verifier.filter(|_| needs_recheck(page, i, roles, prob))
        {
            // Process each ambiguous window only once, even for long entries.
            let start = i / WINDOW * WINDOW;
            if window != Some(start) {
                let part = &nodes[start..(start + WINDOW).min(nodes.len())];
                let (_, logits) = net.forward(&Batch::corpus(&[part], true, false)?)?;
                masked = ops::softmax(&logits, 1)?.to_vec2::<f32>()?;
                window = Some(start);
            }
            let (role, score) = pool_roles(&prob[i], &masked[i - start]);
            decisions[i].rechecked = true;
            decisions[i].translation_changed = role != roles[i];
            roles[i] = role.into();
            scores[i] = score;
        }
        source = match roles[i].as_str() {
            "def" | "ex" => Some(i),
            "zh" | "ex_zh" => source,
            _ => None,
        };
    }
    Ok(decisions)
}

/// Respect the current headword and grammatical section. When several
/// senses are plausible, prefer the one in the example's own DOM subtree.
pub(crate) fn scope_links(blocks: &[Block], roles: &[String], links: &mut [Vec<(usize, f32)>]) {
    let boundary = |i: usize| {
        let b = &blocks[i];
        match roles[i].as_str() {
            "head" => {
                b.text.starts_with('■')
                    || matches!(b.tag.as_str(), "h" | "h1" | "h2" | "h3")
                    || token(
                        &b.hint,
                        &["headword", "lemma", "hwd", "orth", "midashi", "見出し語"],
                    )
            }
            "pos" => token(
                &b.hint,
                &["pos", "hinshi", "partofspeech", "品詞", "词性", "詞性"],
            ),
            _ => false,
        }
    };
    let mut boundaries = (0..roles.len()).filter(|&i| boundary(i)).peekable();
    let mut start = 0;
    let mut def = None;
    let mut example = None;
    for (i, role) in roles.iter().map(String::as_str).enumerate() {
        let list = &mut links[i];
        if boundaries.peek() == Some(&i) {
            boundaries.next();
            start = i;
            def = None;
            example = None;
            continue;
        }
        let parent = match role {
            "ex" | "zh" => def,
            "ex_zh" => example,
            _ => None,
        };
        let end = boundaries.peek().copied().unwrap_or(roles.len());
        list.retain(|&(j, _)| (start..end).contains(&j));
        if let Some(j) = parent {
            let depth = crate::features::common(&blocks[i], &blocks[j]);
            if list.iter().any(|&(k, _)| k == j)
                && list
                    .iter()
                    .all(|&(k, _)| crate::features::common(&blocks[i], &blocks[k]) <= depth)
            {
                list.retain(|&(k, _)| k == j);
            }
        }
        if role == "def" {
            def = Some(i);
            example = None;
        } else if role == "ex" {
            example = Some(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn distribution(values: &[(&str, f32)]) -> Vec<f32> {
        let mut probs = vec![0.; ROLES.len()];
        for &(role, p) in values {
            probs[ROLES.iter().position(|&s| s == role).unwrap()] = p;
        }
        probs
    }

    #[test]
    fn recheck_can_retain_a_translation_or_recover_an_example() {
        let full = distribution(&[("ex_zh", 0.55), ("ex", 0.45)]);
        let agrees = distribution(&[("zh", 0.25), ("ex_zh", 0.30), ("ex", 0.45)]);
        assert_eq!(pool_roles(&full, &agrees).0, "ex_zh");
        let example = distribution(&[("ex", 0.99), ("ex_zh", 0.01)]);
        assert_eq!(pool_roles(&full, &example).0, "ex");
        let uncertain = distribution(&[("def", 0.60), ("ignore", 0.40)]);
        assert_eq!(pool_roles(&full, &uncertain).0, "ignore");
    }

    #[test]
    fn repeated_layout_can_support_a_weak_translation_in_the_next_window() {
        let html = format!("{}<span class='a'>the sky</span><span class='b'>el cielo</span><span class='a'>the sea</span><span class='b'>el mar</span>", "<i>word</i>".repeat(WINDOW - 3));
        let page = super::super::dom::parse(&html);
        let mut roles = vec![String::from("ignore"); WINDOW + 1];
        roles[WINDOW - 1] = "def".into();
        roles[WINDOW] = "zh".into();
        let mut probs = vec![distribution(&[("ignore", 1.)]); WINDOW + 1];
        probs[WINDOW] = distribution(&[("zh", 0.55), ("def", 0.45)]);
        assert!(needs_recheck(&page, WINDOW, &roles, &probs));
        probs[WINDOW - 2] = distribution(&[("zh", 0.98), ("def", 0.02)]);
        assert!(!needs_recheck(&page, WINDOW, &roles, &probs));
    }
}
