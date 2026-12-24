//! Activity and decay heat of a nuclide inventory.

use crate::chain::DepletionChain;

/// Joules per electronvolt (exact, 2019 SI).
pub const JOULE_PER_EV: f64 = 1.602_176_634e-19;

/// Element symbols for Z = 1..=118.
#[rustfmt::skip]
const SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Parses a GNDS nuclide name such as `Am242_m1` into `(Z, A, metastable state)`.
pub fn parse_nuclide_zam(name: &str) -> Option<(u32, u32, u32)> {
    let (ground, state) = match name.split_once("_m") {
        Some((ground, state)) => (ground, parse_digits(state)?),
        None => (name, 0),
    };
    let (symbol, mass) = ground.split_at(ground.find(|c: char| c.is_ascii_digit())?);
    let z = SYMBOLS.iter().position(|s| *s == symbol)? as u32 + 1;
    Some((z, parse_digits(mass)?, state))
}

/// Like `str::parse`, but rejects a leading `+`.
fn parse_digits(text: &str) -> Option<u32> {
    if text.bytes().all(|b| b.is_ascii_digit()) {
        text.parse().ok()
    } else {
        None
    }
}

/// Coarse origin of a nuclide, judged from its atomic number alone.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NuclideCategory {
    /// Z >= 89.
    Actinide,
    /// 28 <= Z <= 72.
    FissionProduct,
    /// Everything else, including names that cannot be parsed.
    ActivationOrLight,
}

/// Classifies a nuclide by atomic number.
pub fn classify_nuclide(name: &str) -> NuclideCategory {
    match parse_nuclide_zam(name) {
        Some((89.., _, _)) => NuclideCategory::Actinide,
        Some((28..=72, _, _)) => NuclideCategory::FissionProduct,
        _ => NuclideCategory::ActivationOrLight,
    }
}

/// Activity, decay heat and solution-quality metrics of an inventory.
///
/// Negative atom counts, which CRAM can produce for trace nuclides, enter all
/// sums unclipped and are reported by the `negative_*` fields.
#[derive(Debug, Clone)]
pub struct InventoryMetrics {
    pub total_atoms: f64,
    pub total_activity_bq: f64,
    pub total_decay_heat_w: f64,
    pub actinide_activity_bq: f64,
    pub fp_activity_bq: f64,
    pub other_activity_bq: f64,
    pub actinide_decay_heat_w: f64,
    pub fp_decay_heat_w: f64,
    pub other_decay_heat_w: f64,
    /// Smallest entry of the inventory; zero if it is empty.
    pub min_concentration: f64,
    pub negative_count: usize,
    /// Sum of the magnitudes of the negative entries.
    pub negative_l1_norm: f64,
    /// Activity by chain index \[Bq\].
    pub per_nuclide_activity_bq: Vec<f64>,
    /// Decay heat by chain index \[W\].
    pub per_nuclide_decay_heat_w: Vec<f64>,
}

impl InventoryMetrics {
    /// The `k` nuclides with the highest decay heat \[W\], in descending order.
    pub fn top_decay_heat(&self, chain: &DepletionChain, k: usize) -> Vec<(String, f64)> {
        top_k(chain, &self.per_nuclide_decay_heat_w, k)
    }

    /// The `k` nuclides with the highest activity \[Bq\], in descending order.
    pub fn top_activity(&self, chain: &DepletionChain, k: usize) -> Vec<(String, f64)> {
        top_k(chain, &self.per_nuclide_activity_bq, k)
    }
}

fn top_k(chain: &DepletionChain, values: &[f64], k: usize) -> Vec<(String, f64)> {
    let mut ranked: Vec<(&str, f64)> = chain
        .nuclides
        .iter()
        .zip(values)
        // Adding 0.0 turns -0.0 into 0.0 so that total_cmp sees a tie.
        .map(|(nuc, &value)| (nuc.name.as_str(), value + 0.0))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    ranked
        .into_iter()
        .take(k)
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

/// Computes the metrics of an inventory given in atoms, ordered as in `chain`.
///
/// # Panics
/// If `atoms.len() != chain.len()`.
pub fn compute_metrics(chain: &DepletionChain, atoms: &[f64]) -> InventoryMetrics {
    assert_eq!(
        atoms.len(),
        chain.len(),
        "inventory length must match the number of chain nuclides"
    );

    let mut m = InventoryMetrics {
        total_atoms: 0.0,
        total_activity_bq: 0.0,
        total_decay_heat_w: 0.0,
        actinide_activity_bq: 0.0,
        fp_activity_bq: 0.0,
        other_activity_bq: 0.0,
        actinide_decay_heat_w: 0.0,
        fp_decay_heat_w: 0.0,
        other_decay_heat_w: 0.0,
        min_concentration: atoms.iter().copied().reduce(f64::min).unwrap_or(0.0),
        negative_count: 0,
        negative_l1_norm: 0.0,
        per_nuclide_activity_bq: Vec::with_capacity(atoms.len()),
        per_nuclide_decay_heat_w: Vec::with_capacity(atoms.len()),
    };

    for (nuc, &n) in chain.nuclides.iter().zip(atoms) {
        let activity = nuc.decay_constant() * n;
        let heat = activity * nuc.decay_energy_ev * JOULE_PER_EV;

        m.total_atoms += n;
        m.total_activity_bq += activity;
        m.total_decay_heat_w += heat;
        let (category_activity, category_heat) = match classify_nuclide(&nuc.name) {
            NuclideCategory::Actinide => {
                (&mut m.actinide_activity_bq, &mut m.actinide_decay_heat_w)
            }
            NuclideCategory::FissionProduct => (&mut m.fp_activity_bq, &mut m.fp_decay_heat_w),
            NuclideCategory::ActivationOrLight => {
                (&mut m.other_activity_bq, &mut m.other_decay_heat_w)
            }
        };
        *category_activity += activity;
        *category_heat += heat;

        if n < 0.0 {
            m.negative_count += 1;
            m.negative_l1_norm -= n;
        }
        m.per_nuclide_activity_bq.push(activity);
        m.per_nuclide_decay_heat_w.push(heat);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::LN_2;

    #[test]
    fn parses_gnds_names() {
        assert_eq!(parse_nuclide_zam("U235"), Some((92, 235, 0)));
        assert_eq!(parse_nuclide_zam("Am242_m1"), Some((95, 242, 1)));
        assert_eq!(parse_nuclide_zam("Xe135_m1"), Some((54, 135, 1)));
        assert_eq!(parse_nuclide_zam("H1"), Some((1, 1, 0)));
        assert_eq!(parse_nuclide_zam("Og294"), Some((118, 294, 0)));
        for bad in [
            "", "U", "235", "Qq12", "u235", "U235m", "U235_m", "U235_m+1", "U235_x1",
        ] {
            assert_eq!(parse_nuclide_zam(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn classifies_by_atomic_number() {
        use NuclideCategory::*;
        for (name, category) in [
            ("Ac227", Actinide),
            ("Ra226", ActivationOrLight),
            ("Ni59", FissionProduct),
            ("Hf178", FissionProduct),
            ("Co60", ActivationOrLight),
            ("Ta181", ActivationOrLight),
            ("unknown", ActivationOrLight),
        ] {
            assert_eq!(classify_nuclide(name), category, "{name}");
        }
    }

    fn chain() -> DepletionChain {
        DepletionChain::from_xml_str(
            r#"<depletion_chain>
              <nuclide name="Pu238" half_life="10.0" decay_energy="5.0e6"/>
              <nuclide name="Cs137" half_life="20.0" decay_energy="1.0e6"/>
              <nuclide name="Co60" half_life="5.0" decay_energy="2.0e6"/>
              <nuclide name="Xe136"/>
              <nuclide name="Ba138"/>
            </depletion_chain>"#,
        )
        .unwrap()
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-14 * expected.abs(),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn computes_activity_and_heat_by_category() {
        let m = compute_metrics(&chain(), &[100.0, 400.0, -10.0, 7.0, -1.0]);
        assert_close(m.total_atoms, 496.0);
        assert_close(m.actinide_activity_bq, 10.0 * LN_2);
        assert_close(m.fp_activity_bq, 20.0 * LN_2);
        assert_close(m.other_activity_bq, -2.0 * LN_2);
        assert_close(m.total_activity_bq, 28.0 * LN_2);
        assert_close(m.actinide_decay_heat_w, 5.0e7 * LN_2 * JOULE_PER_EV);
        assert_close(m.fp_decay_heat_w, 2.0e7 * LN_2 * JOULE_PER_EV);
        assert_close(m.other_decay_heat_w, -4.0e6 * LN_2 * JOULE_PER_EV);
        assert_close(m.total_decay_heat_w, 6.6e7 * LN_2 * JOULE_PER_EV);
        assert_eq!(m.min_concentration, -10.0);
        assert_eq!(m.negative_count, 2);
        assert_eq!(m.negative_l1_norm, 11.0);
        assert_eq!(m.per_nuclide_activity_bq.len(), 5);
        assert_eq!(m.per_nuclide_decay_heat_w[3], 0.0);
    }

    #[test]
    fn ranks_nuclides_with_name_tie_break() {
        let chain = chain();
        let m = compute_metrics(&chain, &[100.0, 400.0, 10.0, 7.0, -1.0]);
        let names = |top: Vec<(String, f64)>| top.into_iter().map(|t| t.0).collect::<Vec<_>>();
        assert_eq!(names(m.top_decay_heat(&chain, 2)), ["Pu238", "Cs137"]);
        assert_eq!(
            names(m.top_activity(&chain, 99)),
            ["Cs137", "Pu238", "Co60", "Ba138", "Xe136"]
        );
    }

    #[test]
    #[should_panic(expected = "inventory length")]
    fn rejects_wrong_inventory_length() {
        compute_metrics(&chain(), &[1.0]);
    }
}
