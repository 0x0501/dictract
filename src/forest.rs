use crate::features::{ROLES, VERSION};
use serde::Deserialize;
#[derive(Deserialize)]
pub struct Forest {
    pub classes: Vec<String>,
    dim: usize,
    // Internal nodes are [feature, floor(threshold), left, right].
    // A leaf is [-1, ...Q16 class scores].
    trees: Vec<Vec<Vec<i32>>>,
}
#[derive(Deserialize)]
pub struct Model {
    pub version: String,
    pub role: Forest,
    pub link: Forest,
}
impl Forest {
    pub fn validate(&self, dim: usize) -> Result<(), String> {
        if self.dim != dim || self.trees.is_empty() || self.trees.len() > 1024 {
            return Err("wrong feature count or forest size".into());
        }
        for tree in &self.trees {
            if tree.is_empty() {
                return Err("empty tree".into());
            }
            for (idx, node) in tree.iter().enumerate() {
                let valid = match node.as_slice() {
                    [-1, ps @ ..] => {
                        ps.len() == self.classes.len() && ps.iter().all(|v| (0..=65535).contains(v))
                    }
                    [f, _, l, r] => {
                        *f >= 0
                            && (*f as usize) < dim
                            && [*l, *r]
                                .iter()
                                .all(|&j| j > idx as i32 && (j as usize) < tree.len())
                    }
                    _ => false,
                };
                if !valid {
                    return Err("malformed node".into());
                }
            }
        }
        Ok(())
    }
    pub fn scores(&self, x: &[i32]) -> Vec<f64> {
        assert_eq!(x.len(), self.dim);
        let mut y = vec![0u32; self.classes.len()];
        for tree in &self.trees {
            let mut j = 0;
            loop {
                let node = &tree[j];
                if node[0] < 0 {
                    for (out, p) in y.iter_mut().zip(&node[1..]) {
                        *out += *p as u32
                    }
                    break;
                }
                j = node[if x[node[0] as usize] <= node[1] { 2 } else { 3 }] as usize;
            }
        }
        y.into_iter()
            .map(|n| n as f64 / (65535.0 * self.trees.len() as f64))
            .collect()
    }
}
impl Model {
    pub fn load(path: &str) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let m: Self = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if m.version != VERSION
            || m.link.classes != ["0", "1"]
            || m.role.classes.is_empty()
            || m.role.classes.iter().any(|r| !ROLES.contains(&r.as_str()))
        {
            return Err("model version/classes mismatch".into());
        }
        m.role.validate(62)?;
        m.link.validate(13)?;
        Ok(m)
    }
}
