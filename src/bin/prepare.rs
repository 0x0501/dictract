use anyhow::Result;
use dictract::corpus;
use std::io::BufRead;
fn main() -> Result<()> {
    if let Some(book) = std::env::args().nth(1) {
        let id = book.parse()?;
        for line in std::io::stdin().lock().lines() {
            println!("{}", corpus::draft(id, &serde_json::from_str(&line?)?));
        }
        return Ok(());
    }
    corpus::prepare()
}
