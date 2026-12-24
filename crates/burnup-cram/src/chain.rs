//! OpenMC depletion chain data model and a dependency-free XML reader for it.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

/// Errors raised while reading a depletion chain.
#[derive(Debug, Clone)]
pub enum ChainError {
    /// The chain file could not be read.
    Io(String),
    /// The document is not well-formed XML or violates the chain schema.
    XmlParse(String),
    /// A nuclide borrows fission yields from a parent that has none.
    MissingFpyParent { nuclide: String, parent: String },
    /// A decay mode points to a nuclide that is not in the chain.
    MissingTarget { nuclide: String, target: String },
}

impl fmt::Display for ChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::XmlParse(msg) => write!(f, "XML parse error: {msg}"),
            Self::MissingFpyParent { nuclide, parent } => write!(
                f,
                "fission yields for {nuclide} borrow from {parent}, which is not in the chain or has no yields"
            ),
            Self::MissingTarget { nuclide, target } => write!(
                f,
                "decay target {target} of nuclide {nuclide} is not in the chain"
            ),
        }
    }
}

impl std::error::Error for ChainError {}

/// One decay branch of a nuclide.
#[derive(Debug, Clone)]
pub struct DecayMode {
    pub decay_type: String,
    pub target: Option<String>,
    pub branching_ratio: f64,
}

/// One neutron-induced reaction branch of a nuclide.
#[derive(Debug, Clone)]
pub struct ReactionPath {
    pub reaction_type: String,
    pub target: Option<String>,
    /// Q value \[eV\].
    pub q_value: f64,
    pub branching_ratio: f64,
}

/// Fission product yields tabulated by incident neutron energy.
#[derive(Debug, Clone)]
pub struct FissionYieldTable {
    /// Incident neutron energies \[eV\], ascending when read from XML.
    pub energies: Vec<f64>,
    /// `(product, yield)` pairs, one list per entry of `energies`.
    pub yields: Vec<Vec<(String, f64)>>,
}

impl FissionYieldTable {
    /// Yields at the lowest tabulated energy.
    pub fn lowest_energy_yields(&self) -> Option<&[(String, f64)]> {
        self.yields_minimizing(|e| e)
    }

    /// Yields at the tabulated energy nearest to `energy_ev`; an equidistant
    /// pair resolves to the entry listed first.
    pub fn yields_at_energy(&self, energy_ev: f64) -> Option<&[(String, f64)]> {
        self.yields_minimizing(|e| (e - energy_ev).abs())
    }

    fn yields_minimizing(&self, key: impl Fn(f64) -> f64) -> Option<&[(String, f64)]> {
        self.energies
            .iter()
            .zip(&self.yields)
            .min_by(|a, b| key(*a.0).total_cmp(&key(*b.0)))
            .map(|(_, yields)| yields.as_slice())
    }
}

/// Decay, reaction and fission yield data of one nuclide.
#[derive(Debug, Clone)]
pub struct NuclideData {
    pub name: String,
    /// Half-life \[s\]; `None` for stable nuclides.
    pub half_life: Option<f64>,
    /// Recoverable energy per decay \[eV\].
    pub decay_energy_ev: f64,
    pub decay_modes: Vec<DecayMode>,
    pub reactions: Vec<ReactionPath>,
    pub fission_yields: Option<FissionYieldTable>,
    /// Nuclide whose fission yields are borrowed, if any.
    pub fpy_parent: Option<String>,
}

impl NuclideData {
    /// Decay constant \[1/s\]; zero for stable nuclides.
    pub fn decay_constant(&self) -> f64 {
        match self.half_life {
            Some(hl) if hl > 0.0 => std::f64::consts::LN_2 / hl,
            _ => 0.0,
        }
    }
}

/// A complete depletion chain; nuclide order defines the matrix index.
#[derive(Debug, Clone)]
pub struct DepletionChain {
    pub nuclides: Vec<NuclideData>,
    pub index_map: HashMap<String, usize>,
    /// Unique reaction types in order of first appearance.
    pub reaction_types: Vec<String>,
}

impl DepletionChain {
    /// Parses an OpenMC depletion chain document, which must define at least one nuclide.
    pub fn from_xml_str(xml: &str) -> Result<Self, ChainError> {
        let root = parse_document(xml)?;
        if root.name != "depletion_chain" {
            return Err(ChainError::XmlParse(format!(
                "root element is <{}>, expected <depletion_chain>",
                root.name
            )));
        }
        let mut nuclides = Vec::new();
        let mut index_map = HashMap::new();
        let mut reaction_types: Vec<String> = Vec::new();

        for elem in root.children_named("nuclide") {
            let nuc = parse_nuclide(elem)?;
            for rx in &nuc.reactions {
                if !reaction_types.contains(&rx.reaction_type) {
                    reaction_types.push(rx.reaction_type.clone());
                }
            }
            if index_map.insert(nuc.name.clone(), nuclides.len()).is_some() {
                return Err(ChainError::XmlParse(format!(
                    "duplicate nuclide {}",
                    nuc.name
                )));
            }
            nuclides.push(nuc);
        }

        if nuclides.is_empty() {
            return Err(ChainError::XmlParse(
                "<depletion_chain> has no <nuclide>".to_string(),
            ));
        }

        resolve_borrowed_yields(&mut nuclides, &index_map)?;
        check_decay_targets(&nuclides, &index_map)?;

        Ok(Self {
            nuclides,
            index_map,
            reaction_types,
        })
    }

    /// Reads and parses an OpenMC depletion chain file.
    pub fn from_xml_file<P: AsRef<Path>>(path: P) -> Result<Self, ChainError> {
        let path = path.as_ref();
        let xml = std::fs::read_to_string(path)
            .map_err(|e| ChainError::Io(format!("{}: {e}", path.display())))?;
        Self::from_xml_str(&xml)
    }

    /// Number of nuclides.
    pub fn len(&self) -> usize {
        self.nuclides.len()
    }

    /// Whether the chain has no nuclides.
    pub fn is_empty(&self) -> bool {
        self.nuclides.is_empty()
    }

    /// Matrix index of a nuclide.
    pub fn nuclide_index(&self, name: &str) -> Option<usize> {
        self.index_map.get(name).copied()
    }

    /// Data of a nuclide.
    pub fn get_nuclide(&self, name: &str) -> Option<&NuclideData> {
        self.nuclide_index(name).map(|i| &self.nuclides[i])
    }

    /// Lowest-energy yields of every nuclide with yield data
    /// (OpenMC `Chain.get_default_fission_yields`).
    pub fn default_fission_yields(&self) -> HashMap<String, Vec<(String, f64)>> {
        self.nuclides
            .iter()
            .filter_map(|nuc| {
                let yields = nuc.fission_yields.as_ref()?.lowest_energy_yields()?;
                Some((nuc.name.clone(), yields.to_vec()))
            })
            .collect()
    }
}

/// Copies yield tables to the nuclides that borrow them. Runs after all
/// nuclides are parsed, so a parent may appear later in the document.
fn resolve_borrowed_yields(
    nuclides: &mut [NuclideData],
    index_map: &HashMap<String, usize>,
) -> Result<(), ChainError> {
    for i in 0..nuclides.len() {
        let Some(parent) = nuclides[i].fpy_parent.clone() else {
            continue;
        };
        // Follow borrowed-from-borrowed links; the visited set stops cycles.
        let mut visited = HashSet::from([i]);
        let mut next = index_map.get(&parent).copied();
        let table = loop {
            match next {
                Some(k) if visited.insert(k) => {
                    if let Some(table) = &nuclides[k].fission_yields {
                        break Some(table.clone());
                    }
                    next = nuclides[k]
                        .fpy_parent
                        .as_ref()
                        .and_then(|p| index_map.get(p).copied());
                }
                _ => break None,
            }
        };
        if table.is_none() {
            return Err(ChainError::MissingFpyParent {
                nuclide: nuclides[i].name.clone(),
                parent,
            });
        }
        nuclides[i].fission_yields = table;
    }
    Ok(())
}

/// Spontaneous fission targets are never used as gain terms, so only the other
/// decay modes need a target inside the chain.
fn check_decay_targets(
    nuclides: &[NuclideData],
    index_map: &HashMap<String, usize>,
) -> Result<(), ChainError> {
    for nuc in nuclides {
        for mode in &nuc.decay_modes {
            if let Some(target) = &mode.target {
                if !mode.decay_type.contains("sf") && !index_map.contains_key(target) {
                    return Err(ChainError::MissingTarget {
                        nuclide: nuc.name.clone(),
                        target: target.clone(),
                    });
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Chain schema
// ---------------------------------------------------------------------------

fn parse_nuclide(elem: &Element<'_>) -> Result<NuclideData, ChainError> {
    let name = elem.required("name", "<nuclide>")?.to_string();
    let half_life = elem.number("half_life", &name)?;
    // Stable nuclides omit the attribute; zero would mean an infinite decay constant.
    if let Some(hl) = half_life.filter(|hl| !hl.is_finite() || *hl <= 0.0) {
        return Err(ChainError::XmlParse(format!(
            "{name}: half_life must be finite and positive, got {hl}"
        )));
    }

    let mut nuc = NuclideData {
        half_life,
        decay_energy_ev: elem.number("decay_energy", &name)?.unwrap_or(0.0),
        decay_modes: Vec::new(),
        reactions: Vec::new(),
        fission_yields: None,
        fpy_parent: None,
        name,
    };

    for decay in elem.children_named("decay") {
        decay.required("branching_ratio", &nuc.name)?;
        nuc.decay_modes.push(DecayMode {
            decay_type: decay.required("type", &nuc.name)?.to_string(),
            target: decay.target(),
            branching_ratio: decay.number("branching_ratio", &nuc.name)?.unwrap_or(0.0),
        });
    }

    for reaction in elem.children_named("reaction") {
        let reaction_type = reaction.required("type", &nuc.name)?.to_string();
        nuc.reactions.push(ReactionPath {
            target: if reaction_type == "fission" {
                None
            } else {
                reaction.target()
            },
            q_value: reaction.number("Q", &nuc.name)?.unwrap_or(0.0),
            branching_ratio: reaction
                .number("branching_ratio", &nuc.name)?
                .unwrap_or(1.0),
            reaction_type,
        });
    }

    if let Some(fpy) = elem.children_named("neutron_fission_yields").next() {
        match fpy.attr("parent") {
            Some(parent) => nuc.fpy_parent = Some(parent.to_string()),
            None => nuc.fission_yields = Some(parse_yield_table(fpy, &nuc.name)?),
        }
    }

    Ok(nuc)
}

fn parse_yield_table(fpy: &Element<'_>, nuclide: &str) -> Result<FissionYieldTable, ChainError> {
    let mut entries = Vec::new();
    for elem in fpy.children_named("fission_yields") {
        elem.required("energy", nuclide)?;
        let energy = elem.number("energy", nuclide)?.unwrap_or(0.0);
        let products: Vec<&str> = elem.child_text("products").split_whitespace().collect();
        let data = parse_numbers(elem.child_text("data"), nuclide)?;
        if products.len() != data.len() {
            return Err(ChainError::XmlParse(format!(
                "{nuclide}: {} fission products but {} yields at {energy} eV",
                products.len(),
                data.len()
            )));
        }
        let yields: Vec<(String, f64)> =
            products.into_iter().map(str::to_string).zip(data).collect();
        entries.push((energy, yields));
    }
    if entries.is_empty() {
        return Err(ChainError::XmlParse(format!(
            "{nuclide}: <neutron_fission_yields> has no <fission_yields>"
        )));
    }
    entries.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (energies, yields): (Vec<f64>, Vec<_>) = entries.into_iter().unzip();

    // The energy attributes are authoritative; <energies> must agree with them.
    if fpy.children_named("energies").next().is_some() {
        let mut listed = parse_numbers(fpy.child_text("energies"), nuclide)?;
        listed.sort_by(f64::total_cmp);
        if listed != energies {
            return Err(ChainError::XmlParse(format!(
                "{nuclide}: <energies> does not match the <fission_yields> energies"
            )));
        }
    }

    Ok(FissionYieldTable { energies, yields })
}

fn parse_numbers(text: &str, context: &str) -> Result<Vec<f64>, ChainError> {
    text.split_whitespace()
        .map(|token| parse_number(token, context))
        .collect()
}

fn parse_number(token: &str, context: &str) -> Result<f64, ChainError> {
    match token.trim().parse::<f64>() {
        Ok(value) if !value.is_nan() => Ok(value),
        _ => Err(ChainError::XmlParse(format!(
            "{context}: invalid number {token:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Minimal XML reader
// ---------------------------------------------------------------------------

/// Deepest accepted element nesting. Elements are dropped recursively, so unbounded nesting
/// could overflow the stack; depletion chains need fewer than ten levels.
const MAX_XML_DEPTH: usize = 64;

/// XML element whose strings borrow from the document where possible.
struct Element<'a> {
    name: &'a str,
    attrs: Vec<(&'a str, Cow<'a, str>)>,
    children: Vec<Element<'a>>,
    text: Cow<'a, str>,
}

impl<'a> Element<'a> {
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.as_ref())
    }

    fn required(&self, name: &str, context: &str) -> Result<&str, ChainError> {
        self.attr(name).ok_or_else(|| {
            ChainError::XmlParse(format!(
                "{context}: <{}> is missing attribute {name:?}",
                self.name
            ))
        })
    }

    fn number(&self, name: &str, context: &str) -> Result<Option<f64>, ChainError> {
        self.attr(name)
            .map(|value| parse_number(value, context))
            .transpose()
    }

    fn target(&self) -> Option<String> {
        self.attr("target")
            .filter(|t| !t.eq_ignore_ascii_case("nothing"))
            .map(str::to_string)
    }

    fn children_named<'s>(&'s self, name: &'s str) -> impl Iterator<Item = &'s Element<'a>> + 's {
        self.children.iter().filter(move |c| c.name == name)
    }

    fn child_text(&self, name: &str) -> &str {
        self.children
            .iter()
            .find(|c| c.name == name)
            .map_or("", |c| c.text.as_ref())
    }

    fn push_text(&mut self, text: Cow<'a, str>) {
        if self.text.is_empty() {
            self.text = text;
        } else {
            self.text.to_mut().push_str(&text);
        }
    }
}

struct Cursor<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn error(&self, msg: impl fmt::Display) -> ChainError {
        let line = self.src[..self.pos].matches('\n').count() + 1;
        ChainError::XmlParse(format!("line {line}: {msg}"))
    }

    fn eat(&mut self, token: &str) -> bool {
        let found = self.rest().starts_with(token);
        if found {
            self.pos += token.len();
        }
        found
    }

    fn skip_whitespace(&mut self) {
        let rest = self.rest();
        self.pos += rest.len() - rest.trim_start().len();
    }

    /// Returns the text before `token` and moves past `token`.
    fn take_until(&mut self, token: &str) -> Result<&'a str, ChainError> {
        let rest = self.rest();
        let end = rest
            .find(token)
            .ok_or_else(|| self.error(format!("expected {token:?} before end of document")))?;
        self.pos += end + token.len();
        Ok(&rest[..end])
    }

    fn take_name(&mut self) -> Result<&'a str, ChainError> {
        let rest = self.rest();
        let end = rest
            .find(|c: char| c.is_whitespace() || "=/><\"'&".contains(c))
            .unwrap_or(rest.len());
        if end == 0 {
            return Err(self.error("expected a name"));
        }
        self.pos += end;
        Ok(&rest[..end])
    }

    /// Parses a start tag after its `<`; the flag is true if self-closing.
    fn take_start_tag(&mut self) -> Result<(Element<'a>, bool), ChainError> {
        let mut elem = Element {
            name: self.take_name()?,
            attrs: Vec::new(),
            children: Vec::new(),
            text: Cow::Borrowed(""),
        };
        loop {
            self.skip_whitespace();
            if self.eat("/>") {
                return Ok((elem, true));
            }
            if self.eat(">") {
                return Ok((elem, false));
            }
            let key = self.take_name()?;
            self.skip_whitespace();
            if !self.eat("=") {
                return Err(self.error(format!("expected '=' after attribute {key}")));
            }
            self.skip_whitespace();
            let quote = if self.eat("\"") {
                "\""
            } else if self.eat("'") {
                "'"
            } else {
                return Err(self.error(format!("attribute {key} is not quoted")));
            };
            let raw = self.take_until(quote)?;
            let value = self.unescape(raw)?;
            if elem.attr(key).is_some() {
                return Err(self.error(format!("duplicate attribute {key}")));
            }
            elem.attrs.push((key, value));
        }
    }

    fn unescape(&self, raw: &'a str) -> Result<Cow<'a, str>, ChainError> {
        if !raw.contains('&') {
            return Ok(Cow::Borrowed(raw));
        }
        let mut out = String::with_capacity(raw.len());
        let mut rest = raw;
        while let Some(amp) = rest.find('&') {
            out.push_str(&rest[..amp]);
            let tail = &rest[amp + 1..];
            let end = tail
                .find(';')
                .ok_or_else(|| self.error("unterminated entity reference"))?;
            let entity = &tail[..end];
            let decoded = match entity {
                "lt" => Some('<'),
                "gt" => Some('>'),
                "amp" => Some('&'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => entity
                    .strip_prefix('#')
                    .and_then(|code| match code.strip_prefix('x') {
                        Some(hex) => u32::from_str_radix(hex, 16).ok(),
                        None => code.parse().ok(),
                    })
                    .and_then(char::from_u32),
            };
            out.push(decoded.ok_or_else(|| self.error(format!("unknown entity &{entity};")))?);
            rest = &tail[end + 1..];
        }
        out.push_str(rest);
        Ok(Cow::Owned(out))
    }
}

fn parse_document(xml: &str) -> Result<Element<'_>, ChainError> {
    let mut cur = Cursor {
        src: xml.strip_prefix('\u{feff}').unwrap_or(xml),
        pos: 0,
    };
    let mut open: Vec<Element<'_>> = Vec::new();
    let mut root = None;

    while !cur.rest().is_empty() {
        let completed = if cur.eat("<!--") {
            cur.take_until("-->")?;
            None
        } else if cur.eat("<![CDATA[") {
            let text = cur.take_until("]]>")?;
            match open.last_mut() {
                Some(parent) => parent.push_text(Cow::Borrowed(text)),
                None => return Err(cur.error("character data outside the root element")),
            }
            None
        } else if cur.eat("<?") {
            cur.take_until("?>")?;
            None
        } else if cur.eat("<!") {
            cur.take_until(">")?;
            None
        } else if cur.eat("</") {
            let name = cur.take_name()?;
            cur.skip_whitespace();
            if !cur.eat(">") {
                return Err(cur.error(format!("malformed closing tag </{name}>")));
            }
            match open.pop() {
                Some(elem) if elem.name == name => Some(elem),
                Some(elem) => {
                    return Err(cur.error(format!("<{}> closed by </{name}>", elem.name)));
                }
                None => return Err(cur.error(format!("unexpected closing tag </{name}>"))),
            }
        } else if cur.eat("<") {
            if open.len() >= MAX_XML_DEPTH {
                return Err(cur.error(format!(
                    "elements are nested deeper than {MAX_XML_DEPTH} levels"
                )));
            }
            let (elem, self_closing) = cur.take_start_tag()?;
            if self_closing {
                Some(elem)
            } else {
                open.push(elem);
                None
            }
        } else {
            let rest = cur.rest();
            let raw = &rest[..rest.find('<').unwrap_or(rest.len())];
            match open.last_mut() {
                Some(parent) => parent.push_text(cur.unescape(raw)?),
                None if raw.trim().is_empty() => {}
                None => return Err(cur.error("character data outside the root element")),
            }
            cur.pos += raw.len();
            None
        };

        if let Some(elem) = completed {
            match open.last_mut() {
                Some(parent) => parent.children.push(elem),
                None if root.is_none() => root = Some(elem),
                None => return Err(cur.error("more than one root element")),
            }
        }
    }

    if let Some(elem) = open.last() {
        return Err(cur.error(format!("<{}> is never closed", elem.name)));
    }
    root.ok_or_else(|| cur.error("document has no root element"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI: &str = r#"<?xml version="1.0"?>
<!-- comment with <nuclide name="Fake"/> inside -->
<depletion_chain>
  <nuclide name="U234" half_life="7.7e12" decay_modes="1" decay_energy="4.8e6" reactions="1">
    <decay type="alpha" target="Th230" branching_ratio="1.0"/>
    <source type="discrete" particle="photon">
      <parameters>1.0 2.0 0.5 0.5</parameters>
    </source>
    <source type="mixture" particle="electron">
      <pair probability="1.0"><dist type="discrete"><parameters>1.0 1.0</parameters></dist></pair>
    </source>
    <reaction type="fission" Q="1.9e8" target="U234"/>
    <neutron_fission_yields parent="U235"></neutron_fission_yields>
  </nuclide>
  <nuclide name='U235' reactions = '3'>
    <reaction type='(n,gamma)' Q='6.5e6' target='U234' branching_ratio='0.25' />
    <reaction type="(n,2n)" target="Nothing"/>
    <reaction type="fission" Q="1.9e8"/>
    <neutron_fission_yields>
      <energies>5.0e5 0.0253</energies>
      <fission_yields energy="5.0e5">
        <products>Xe135 I135</products>
        <data>0.02 0.05</data>
      </fission_yields>
      <fission_yields energy="0.0253">
        <products>Xe135
                  I135</products>
        <data>0.01 <!-- split -->0.06</data>
      </fission_yields>
    </neutron_fission_yields>
  </nuclide>
  <nuclide name="U238" half_life="1.4e17" reactions="0">
    <decay type="sf" target="NotInChain" branching_ratio="1.0"/>
    <neutron_fission_yields parent="U234"/>
  </nuclide>
  <nuclide name="Th230"/>
  <nuclide name="I135"/>
  <nuclide name="Xe135"/>
</depletion_chain>
"#;

    fn parse_error(xml: &str) -> ChainError {
        DepletionChain::from_xml_str(xml).unwrap_err()
    }

    #[test]
    fn parses_nuclides_decays_and_reactions() {
        let chain = DepletionChain::from_xml_str(MINI).unwrap();
        assert_eq!(chain.len(), 6);
        assert!(!chain.is_empty());
        assert_eq!(chain.nuclide_index("Th230"), Some(3));
        assert_eq!(chain.nuclide_index("Fake"), None);
        assert_eq!(chain.reaction_types, ["fission", "(n,gamma)", "(n,2n)"]);

        let u234 = chain.get_nuclide("U234").unwrap();
        assert_eq!(u234.decay_energy_ev, 4.8e6);
        assert_eq!(u234.decay_constant(), std::f64::consts::LN_2 / 7.7e12);
        assert_eq!(u234.decay_modes[0].target.as_deref(), Some("Th230"));
        // Elements after <source> are still seen, and fission has no target.
        assert_eq!(u234.reactions.len(), 1);
        assert_eq!(u234.reactions[0].target, None);

        let u235 = chain.get_nuclide("U235").unwrap();
        assert_eq!(u235.decay_constant(), 0.0);
        assert_eq!(u235.reactions[0].branching_ratio, 0.25);
        assert_eq!(u235.reactions[1].target, None);
        assert_eq!(u235.reactions[1].q_value, 0.0);
        assert_eq!(u235.reactions[1].branching_ratio, 1.0);
    }

    #[test]
    fn resolves_yields_from_later_and_indirect_parents() {
        let chain = DepletionChain::from_xml_str(MINI).unwrap();
        let expected = [("Xe135".to_string(), 0.01), ("I135".to_string(), 0.06)];
        let defaults = chain.default_fission_yields();
        assert_eq!(defaults.len(), 3);
        for name in ["U234", "U235", "U238"] {
            assert_eq!(defaults[name], expected, "{name}");
        }
        let u234 = chain.get_nuclide("U234").unwrap();
        assert_eq!(u234.fpy_parent.as_deref(), Some("U235"));
    }

    #[test]
    fn looks_up_yields_by_energy() {
        let table = FissionYieldTable {
            energies: vec![5.0e5, 0.0253, 1.4e7],
            yields: [1.0, 2.0, 3.0].map(|y| vec![("X".into(), y)]).to_vec(),
        };
        assert_eq!(table.lowest_energy_yields().unwrap()[0].1, 2.0);
        assert_eq!(table.yields_at_energy(5.0e5).unwrap()[0].1, 1.0);
        assert_eq!(table.yields_at_energy(1.0e9).unwrap()[0].1, 3.0);
        let empty = FissionYieldTable {
            energies: vec![],
            yields: vec![],
        };
        assert!(empty.lowest_energy_yields().is_none());
    }

    #[test]
    fn reports_unresolved_references() {
        let missing = r#"<depletion_chain><nuclide name="A"><neutron_fission_yields parent="B"/></nuclide></depletion_chain>"#;
        assert!(matches!(
            parse_error(missing),
            ChainError::MissingFpyParent { nuclide, parent } if nuclide == "A" && parent == "B"
        ));
        let cycle = r#"<depletion_chain><nuclide name="A"><neutron_fission_yields parent="B"/></nuclide>
            <nuclide name="B"><neutron_fission_yields parent="A"/></nuclide></depletion_chain>"#;
        assert!(matches!(
            parse_error(cycle),
            ChainError::MissingFpyParent { .. }
        ));
        let target = r#"<depletion_chain><nuclide name="A" half_life="1">
            <decay type="beta-" target="B" branching_ratio="1"/></nuclide></depletion_chain>"#;
        assert!(matches!(
            parse_error(target),
            ChainError::MissingTarget { nuclide, target } if nuclide == "A" && target == "B"
        ));
    }

    #[test]
    fn rejects_malformed_documents() {
        // The reason is checked too: several of these would also fail as empty chains.
        for (xml, reason) in [
            ("", "no root element"),
            ("<depletion_chain>", "never closed"),
            ("<depletion_chain></d>", "closed by </d>"),
            ("</depletion_chain>", "unexpected closing tag"),
            (
                "<depletion_chain/><depletion_chain/>",
                "more than one root element",
            ),
            ("text<depletion_chain/>", "outside the root element"),
            (
                "<depletion_chain><!-- open</depletion_chain>",
                "before end of document",
            ),
            ("<depletion_chain a=1/>", "not quoted"),
            ("<depletion_chain a='1' a='2'/>", "duplicate attribute"),
            (
                "<depletion_chain>&bogus;</depletion_chain>",
                "unknown entity",
            ),
            (
                r#"<depletion_chain><nuclide/></depletion_chain>"#,
                r#"missing attribute "name""#,
            ),
            (
                r#"<depletion_chain><nuclide name="A" half_life="soon"/></depletion_chain>"#,
                "invalid number",
            ),
            (
                r#"<depletion_chain><nuclide name="A"></depletion_chain>"#,
                "<nuclide> closed by",
            ),
            (
                r#"<depletion_chain><nuclide name="A"/><nuclide name="A"/></depletion_chain>"#,
                "duplicate nuclide A",
            ),
            (
                r#"<depletion_chain><nuclide name="A"><decay type="beta-"/></nuclide></depletion_chain>"#,
                r#"missing attribute "branching_ratio""#,
            ),
            (
                r#"<depletion_chain><nuclide name="A"><neutron_fission_yields><fission_yields energy="1">
                   <products>X Y</products><data>1</data></fission_yields>
                   </neutron_fission_yields></nuclide></depletion_chain>"#,
                "2 fission products but 1 yields",
            ),
            (
                r#"<depletion_chain><nuclide name="A"><neutron_fission_yields><energies>1 2</energies>
                   <fission_yields energy="1"><products>X</products><data>1</data></fission_yields>
                   </neutron_fission_yields></nuclide></depletion_chain>"#,
                "<energies> does not match",
            ),
        ] {
            assert!(
                matches!(parse_error(xml), ChainError::XmlParse(msg) if msg.contains(reason)),
                "{xml:?}"
            );
        }
    }

    #[test]
    fn decodes_entities_and_quoted_angle_brackets() {
        let xml = r#"<depletion_chain><nuclide name="A&amp;&#66;&#x43;>"/></depletion_chain>"#;
        let chain = DepletionChain::from_xml_str(xml).unwrap();
        assert_eq!(chain.nuclides[0].name, "A&BC>");
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let err = DepletionChain::from_xml_file("/nonexistent/chain.xml").unwrap_err();
        assert!(matches!(err, ChainError::Io(_)));
        assert!(err.to_string().contains("/nonexistent/chain.xml"));
    }

    #[test]
    fn reads_casl_chain() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let path = Path::new(&home).join("openmc/data/chain_casl_pwr.xml");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let chain = DepletionChain::from_xml_file(path).unwrap();
        assert_eq!(chain.len(), 228);
        let radioactive = chain.nuclides.iter().filter(|n| n.decay_constant() > 0.0);
        assert_eq!(radioactive.count(), 133);
        assert_eq!(chain.default_fission_yields().len(), 39);
        assert_eq!(
            chain.reaction_types,
            [
                "(n,gamma)",
                "(n,p)",
                "(n,a)",
                "(n,2n)",
                "(n,3n)",
                "(n,4n)",
                "fission"
            ]
        );
    }

    #[test]
    fn rejects_deep_nesting() {
        let nested = |levels: usize| {
            format!(
                "<depletion_chain><nuclide name='A'/>{}{}</depletion_chain>",
                "<x>".repeat(levels),
                "</x>".repeat(levels)
            )
        };
        // The root element is the first level.
        assert!(DepletionChain::from_xml_str(&nested(MAX_XML_DEPTH - 1)).is_ok());
        for levels in [MAX_XML_DEPTH, 200_000] {
            assert!(matches!(
                parse_error(&nested(levels)),
                ChainError::XmlParse(msg) if msg.contains("nested deeper")
            ));
        }
        // Never closed: the open elements must not pile up either.
        assert!(matches!(
            parse_error(&"<depletion_chain>".repeat(200_000)),
            ChainError::XmlParse(msg) if msg.contains("nested deeper")
        ));
    }

    #[test]
    fn rejects_documents_that_are_not_chains() {
        for xml in [
            r#"<materials><nuclide name="A"/></materials>"#,
            r#"<x><depletion_chain><nuclide name="A"/></depletion_chain></x>"#,
        ] {
            assert!(matches!(
                parse_error(xml),
                ChainError::XmlParse(msg) if msg.contains("expected <depletion_chain>")
            ));
        }
        for xml in [
            "<depletion_chain/>",
            "<depletion_chain></depletion_chain>",
            "<depletion_chain><other/></depletion_chain>",
        ] {
            assert!(matches!(
                parse_error(xml),
                ChainError::XmlParse(msg) if msg.contains("no <nuclide>")
            ));
        }
    }

    #[test]
    fn rejects_half_lives_that_are_not_positive_and_finite() {
        for value in ["0", "0.0", "-0.0", "-1", "NaN", "inf", "-inf", "1e999"] {
            let xml = format!(
                r#"<depletion_chain><nuclide name="A" half_life="{value}"/></depletion_chain>"#
            );
            // NaN is not accepted as a number anywhere in the document.
            let reason = if value == "NaN" {
                "invalid number"
            } else {
                "half_life must be"
            };
            assert!(
                matches!(parse_error(&xml), ChainError::XmlParse(msg) if msg.contains(reason)),
                "{value}"
            );
        }
    }
}
