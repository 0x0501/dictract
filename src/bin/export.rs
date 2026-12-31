use anyhow::{ensure, Context, Result};
use dictract::corpus::sources;
use mdictlib::{Limits, MddFile, MdxFile, OpenOptions};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

fn be32(data: &[u8], i: usize) -> Result<usize> {
    Ok(u32::from_be_bytes(data.get(i..i + 4).context("missing size")?.try_into()?) as usize)
}

// This v1 file has a few invalid GBK sequences. Verify LZO payloads and
// one NUL-terminated record per key before pairing them in physical order.
fn legacy(path: &Path, dict: &MdxFile, w: &mut impl Write, info: &mut Value) -> Result<u64> {
    let bytes = fs::read(path)?;
    let h = be32(&bytes, 0)? + 8;
    let idx = h + 16 + be32(&bytes, h + 8)? + be32(&bytes, h + 12)?;
    let mut off = idx + 16 + be32(&bytes, idx + 8)?;
    let mut text = vec![];
    for i in 0..be32(&bytes, idx)? {
        let len = be32(&bytes, idx + 16 + 8 * i)?;
        let size = be32(&bytes, idx + 20 + 8 * i)?;
        let block = bytes.get(off..off + len).context("invalid LZO size")?;
        ensure!(block.starts_with(&[1, 0, 0, 0]) && size <= 1 << 24 && len >= 8);
        let mut buf = vec![0; size];
        ensure!(lzokay::decompress::decompress(&block[8..], &mut buf)? == size);
        ensure!(adler2::adler32_slice(&buf) as usize == be32(block, 4)?);
        text.extend(buf);
        off += len;
    }
    ensure!(
        text.last() == Some(&0) && text.iter().filter(|&&x| x == 0).count() as u64 == dict.len()
    );
    let mut damaged = 0;
    let mut count = 0;
    for (k, b) in dict.keys().zip(text.split(|&x| x == 0)) {
        let k = k?;
        let (html, lossy) = encoding_rs::GB18030.decode_without_bom_handling(b);
        let mut row = json!({"word":k.key(),"html":html});
        if lossy {
            damaged += 1;
            row["invalid_bytes"] = json!(b);
        }
        writeln!(w, "{row}")?;
        count += 1;
    }
    info["decode_warnings"] = json!(damaged);
    Ok(count)
}

fn export(path: &Path, i: usize, dir: &Path) -> Result<Value> {
    let ext = sources::kind(path);
    let mut hash = blake3::Hasher::new();
    hash.update_reader(File::open(path)?)?;
    let mut info = json!({"path":path,"bytes":fs::metadata(path)?.len(),"blake3":hash.finalize().to_hex().as_str(),"kind":ext,"source":i});
    let opts = OpenOptions::new().with_limits(Limits::large_dictionary());
    let tmp = dir.join(format!("{i:02}.tmp"));
    let mut n = 0u64;
    let name = format!("{i:02}.jsonl");
    match ext.as_str() {
        "mdx" | "html" => {
            let mut w = BufWriter::new(File::create(&tmp)?);
            if ext == "html" {
                let text = fs::read_to_string(path)?;
                writeln!(
                    w,
                    "{}",
                    json!({"word":path.file_stem().and_then(|s|s.to_str()),"html":text})
                )?;
                n = 1;
            } else {
                // A sparse scratch copy lets the library enumerate the intact ODE key
                // index. Stop at the first incomplete record block. Never emit padding.
                let scratch = dir.join(format!("{i:02}.partial.mdx"));
                let partial =
                    path.ends_with("ODE_1912205.mdx") && fs::metadata(path)?.len() == 75_986_599;
                let dict = if partial {
                    fs::copy(path, &scratch)?;
                    File::options()
                        .write(true)
                        .open(&scratch)?
                        .set_len(91_789_571)?;
                    MdxFile::open_with_options(&scratch, &opts)?
                } else {
                    MdxFile::open_with_options(path, &opts)?
                };
                if dict.header().encoding_label() == Some("GBK")
                    && dict.header().generated_by_engine_version() == "1.2"
                {
                    n = legacy(path, &dict, &mut w, &mut info)?;
                } else {
                    for rec in dict.entries() {
                        if partial && rec.is_err() {
                            info["error"] =
                                json!(rec.err().context("expected damaged block")?.to_string());
                            break;
                        }
                        let e = rec.with_context(|| format!("MDX record {n}"))?;
                        writeln!(w, "{}", json!({"word":e.key(),"html":e.text()}))?;
                        n += 1;
                    }
                }
                info["declared"] = json!(dict.len());
                if partial {
                    ensure!(n > 0 && n < dict.len());
                    let mut missing =
                        BufWriter::new(File::create(dir.join(format!("{i:02}.missing.jsonl")))?);
                    let mut lost = 0;
                    for k in dict.keys().skip(n as usize) {
                        let k = k?;
                        writeln!(
                            missing,
                            "{}",
                            json!({"ordinal":k.ordinal().get(),"word":k.key()})
                        )?;
                        lost += 1;
                    }
                    missing.flush()?;
                    ensure!(n + lost == dict.len());
                    info["missing"] = json!(lost);
                    drop(dict);
                    fs::remove_file(&scratch)?;
                } else {
                    ensure!(n == dict.len(), "entry count mismatch");
                }
            }
            w.flush()?;
        }
        "mdd" => {
            let mut w = BufWriter::new(File::create(&tmp)?);
            let dict = MddFile::open_with_options(path, &opts)?;
            for rec in dict.resources() {
                let r = rec.with_context(|| format!("MDD record {n}"))?;
                writeln!(
                    w,
                    "{}",
                    json!({"ordinal":n,"key":r.key(),"bytes":r.bytes().len(),"blake3":blake3::hash(r.bytes()).to_hex().as_str()})
                )?;
                n += 1;
            }
            ensure!(n == dict.len(), "resource count mismatch");
            w.flush()?;
        }
        _ => return Ok(info),
    }
    fs::rename(tmp, dir.join(&name))?;
    info["raw"] = json!(name);
    info["records"] = json!(n);
    Ok(info)
}
fn main() -> Result<()> {
    let files = sources::inventory(&sources::registry()?)?;
    let dir = Path::new("data/corpus/raw");
    fs::create_dir_all(dir)?;
    let items: Vec<_> = files
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let result = export(p, i, dir).with_context(|| p.display().to_string());
            match &result {
                Ok(v) => eprintln!("{i:02} {} {}", v["kind"], v["records"]),
                Err(e) => eprintln!("ERROR {i} {e:#}"),
            };
            result
        })
        .collect();
    let manifest = items.into_iter().collect::<Result<Vec<_>>>()?;
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}
