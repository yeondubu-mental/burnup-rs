//! Transmutation matrix assembly equivalent to OpenMC 0.16.0 `Chain.form_matrix`.
//!
//! Matrices follow `dN/dt = A N`: column `i` holds the losses of nuclide `i`
//! on the diagonal and the gains of its products off the diagonal.

use std::collections::{HashMap, HashSet};

use crate::chain::DepletionChain;
use crate::sparse::CscMatrix;

/// Dense table of reaction rates \[1/s per atom\] by nuclide and reaction type.
#[derive(Debug, Clone)]
pub struct ReactionRates {
    /// Row-major storage: `rates[nuc_idx * n_reactions + rx_idx]`.
    pub rates: Vec<f64>,
    pub nuclide_map: HashMap<String, usize>,
    pub rx_map: HashMap<String, usize>,
    pub n_nuclides: usize,
    pub n_reactions: usize,
}

impl ReactionRates {
    /// Creates a zero-filled table covering every nuclide and reaction of `chain`.
    pub fn new(chain: &DepletionChain) -> Self {
        let n_nuclides = chain.len();
        let n_reactions = chain.reaction_types.len();
        Self {
            rates: vec![0.0; n_nuclides * n_reactions],
            nuclide_map: chain.index_map.clone(),
            rx_map: chain
                .reaction_types
                .iter()
                .enumerate()
                .map(|(i, rx)| (rx.clone(), i))
                .collect(),
            n_nuclides,
            n_reactions,
        }
    }

    /// Sets a rate; returns `false` if the nuclide or reaction is unknown.
    pub fn set(&mut self, nuclide: &str, reaction: &str, rate: f64) -> bool {
        match (self.nuclide_index(nuclide), self.reaction_index(reaction)) {
            (Some(i), Some(j)) => {
                self.set_by_index(i, j, rate);
                true
            }
            _ => false,
        }
    }

    /// Sets a rate by index.
    ///
    /// # Panics
    /// If either index is out of range.
    pub fn set_by_index(&mut self, nuc_idx: usize, rx_idx: usize, rate: f64) {
        let k = self.offset(nuc_idx, rx_idx);
        self.rates[k] = rate;
    }

    /// Returns a rate, or zero if the nuclide or reaction is unknown.
    pub fn get(&self, nuclide: &str, reaction: &str) -> f64 {
        match (self.nuclide_index(nuclide), self.reaction_index(reaction)) {
            (Some(i), Some(j)) => self.get_by_index(i, j),
            _ => 0.0,
        }
    }

    /// Returns a rate by index.
    ///
    /// # Panics
    /// If either index is out of range.
    pub fn get_by_index(&self, nuc_idx: usize, rx_idx: usize) -> f64 {
        self.rates[self.offset(nuc_idx, rx_idx)]
    }

    /// Column index of a reaction type.
    pub fn reaction_index(&self, reaction: &str) -> Option<usize> {
        self.rx_map.get(reaction).copied()
    }

    /// Row index of a nuclide.
    pub fn nuclide_index(&self, nuclide: &str) -> Option<usize> {
        self.nuclide_map.get(nuclide).copied()
    }

    fn offset(&self, nuc_idx: usize, rx_idx: usize) -> usize {
        // An out-of-range reaction would otherwise alias the next nuclide's row.
        assert!(
            nuc_idx < self.n_nuclides && rx_idx < self.n_reactions,
            "reaction rate index ({nuc_idx}, {rx_idx}) out of range"
        );
        nuc_idx * self.n_reactions + rx_idx
    }
}

/// Light particles emitted by a reaction (OpenMC `REACTIONS[..].secondaries`).
fn reaction_secondaries(r_type: &str) -> &'static [&'static str] {
    match r_type {
        "(n,p)" | "(n,np)" | "(n,2np)" | "(n,3np)" | "(n,4np)" | "(n,5np)" | "(n,6np)"
        | "(n,7np)" => &["H1"],
        "(n,d)" | "(n,nd)" | "(n,2nd)" | "(n,3nd)" | "(n,4nd)" | "(n,5nd)" | "(n,6nd)" => &["H2"],
        "(n,t)" | "(n,nt)" | "(n,2nt)" | "(n,3nt)" | "(n,4nt)" | "(n,5nt)" | "(n,6nt)" => &["H3"],
        "(n,3He)" | "(n,n3He)" | "(n,2n3He)" | "(n,3n3He)" | "(n,4n3He)" => &["He3"],
        "(n,a)" | "(n,na)" | "(n,2na)" | "(n,3na)" | "(n,4na)" | "(n,5na)" | "(n,6na)"
        | "(n,7na)" => &["He4"],
        "(n,2a)" | "(n,n2a)" | "(n,2n2a)" | "(n,3n2a)" | "(n,4n2a)" => &["He4", "He4"],
        "(n,3a)" | "(n,n3a)" => &["He4", "He4", "He4"],
        "(n,2p)" | "(n,n2p)" | "(n,2n2p)" | "(n,3n2p)" | "(n,4n2p)" | "(n,5n2p)" => &["H1", "H1"],
        "(n,3p)" | "(n,n3p)" => &["H1", "H1", "H1"],
        "(n,pa)" | "(n,npa)" | "(n,2npa)" | "(n,3npa)" | "(n,4npa)" => &["H1", "He4"],
        "(n,3n2pa)" => &["H1", "H1", "He4"],
        "(n,pd)" | "(n,npd)" => &["H1", "H2"],
        "(n,pt)" | "(n,npt)" => &["H1", "H3"],
        "(n,p3He)" | "(n,np3He)" => &["H1", "He3"],
        "(n,dt)" | "(n,ndt)" => &["H2", "H3"],
        "(n,d3He)" | "(n,nd3He)" => &["H2", "He3"],
        "(n,da)" | "(n,nda)" => &["H2", "He4"],
        "(n,d2a)" | "(n,nd2a)" => &["H2", "He4", "He4"],
        "(n,nt3He)" => &["H3", "He3"],
        "(n,ta)" | "(n,nta)" => &["H3", "He4"],
        "(n,t2a)" | "(n,nt2a)" => &["H3", "He4", "He4"],
        "(n,3Hea)" => &["He3", "He4"],
        _ => &[],
    }
}

impl DepletionChain {
    /// Decay part of the transmutation matrix (OpenMC `Chain.decay_matrix`).
    ///
    /// Spontaneous fission contributes a loss but no gain, even when the chain
    /// lists a target for it.
    ///
    /// # Panics
    /// If a decay target is not in the chain. Chains read from XML are checked
    /// for this during parsing.
    pub fn decay_matrix(&self) -> CscMatrix {
        let mut triplets = Vec::new();
        for (i, nuc) in self.nuclides.iter().enumerate() {
            let lambda = nuc.decay_constant();
            if lambda != 0.0 {
                triplets.push((i, i, -lambda));
            }
            for dm in &nuc.decay_modes {
                let branch_val = dm.branching_ratio * lambda;
                if branch_val == 0.0 {
                    continue;
                }
                if !dm.decay_type.contains("sf") {
                    if let Some(target) = &dm.target {
                        triplets.push((self.index_map[target], i, branch_val));
                    }
                }
                if dm.decay_type.contains("alpha") {
                    if let Some(&k) = self.index_map.get("He4") {
                        let count = dm.decay_type.matches("alpha").count() as f64;
                        triplets.push((k, i, count * branch_val));
                    }
                } else if dm.decay_type.contains('p') {
                    if let Some(&k) = self.index_map.get("H1") {
                        let count = dm.decay_type.matches('p').count() as f64;
                        triplets.push((k, i, count * branch_val));
                    }
                }
            }
        }
        CscMatrix::from_triplets(self.len(), self.len(), &triplets)
    }

    /// Reaction part of the transmutation matrix (OpenMC `Chain.form_rxn_matrix`).
    ///
    /// `fission_yields` maps each fissioning nuclide to its product yields and
    /// defaults to [`DepletionChain::default_fission_yields`]. Reaction targets
    /// and fission products outside the chain produce no gain term, whereas
    /// OpenMC raises `KeyError` for them.
    pub fn rxn_matrix(
        &self,
        rates: &ReactionRates,
        fission_yields: Option<&HashMap<String, Vec<(String, f64)>>>,
    ) -> CscMatrix {
        let defaults;
        let fission_yields = match fission_yields {
            Some(yields) => yields,
            None => {
                defaults = self.default_fission_yields();
                &defaults
            }
        };

        let mut triplets = Vec::new();
        for (i, nuc) in self.nuclides.iter().enumerate() {
            // A reaction split over several branches is a single loss.
            let mut seen_reactions: HashSet<&str> = HashSet::new();
            for rx in &nuc.reactions {
                let path_rate = rates.get(&nuc.name, &rx.reaction_type);
                if seen_reactions.insert(rx.reaction_type.as_str()) && path_rate != 0.0 {
                    triplets.push((i, i, -path_rate));
                }
                if path_rate == 0.0 {
                    continue;
                }

                if rx.reaction_type != "fission" {
                    let gain = path_rate * rx.branching_ratio;
                    let secondaries = reaction_secondaries(&rx.reaction_type).iter().copied();
                    for product in rx.target.as_deref().into_iter().chain(secondaries) {
                        if let Some(&k) = self.index_map.get(product) {
                            triplets.push((k, i, gain));
                        }
                    }
                } else if let Some(yields) = fission_yields.get(&nuc.name) {
                    for (product, y) in yields {
                        let gain = y * path_rate;
                        if gain != 0.0 {
                            if let Some(&k) = self.index_map.get(product) {
                                triplets.push((k, i, gain));
                            }
                        }
                    }
                }
            }
        }
        CscMatrix::from_triplets(self.len(), self.len(), &triplets)
    }

    /// Full transmutation matrix, decay plus reactions (OpenMC `Chain.form_matrix`).
    pub fn form_matrix(
        &self,
        rates: &ReactionRates,
        fission_yields: Option<&HashMap<String, Vec<(String, f64)>>>,
    ) -> CscMatrix {
        self.decay_matrix()
            .add(&self.rxn_matrix(rates, fission_yields))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI: &str = r#"<depletion_chain>
  <nuclide name="H1"/>
  <nuclide name="He4"/>
  <nuclide name="Am241" reactions="2">
    <reaction type="(n,gamma)" target="Am242" branching_ratio="0.9"/>
    <reaction type="(n,gamma)" target="Am242_m1" branching_ratio="0.1"/>
    <reaction type="(n,pa)" target="Nothing"/>
  </nuclide>
  <nuclide name="Am242"/>
  <nuclide name="Am242_m1"/>
  <nuclide name="U238" half_life="100.0">
    <decay type="sf" target="U238" branching_ratio="0.25"/>
    <decay type="alpha" target="Th234" branching_ratio="0.75"/>
    <reaction type="fission"/>
    <neutron_fission_yields>
      <energies>0.0253 500000.0</energies>
      <fission_yields energy="0.0253"><products>I135 Xe135 Zz1</products><data>0.06 0.0 0.5</data></fission_yields>
      <fission_yields energy="500000.0"><products>I135</products><data>0.05</data></fission_yields>
    </neutron_fission_yields>
  </nuclide>
  <nuclide name="Th234"/>
  <nuclide name="I135" half_life="10.0">
    <decay type="beta-,p,p" target="Xe135" branching_ratio="1.0"/>
  </nuclide>
  <nuclide name="Xe135"/>
</depletion_chain>"#;

    fn mini() -> DepletionChain {
        DepletionChain::from_xml_str(MINI).unwrap()
    }

    fn entry(chain: &DepletionChain, m: &CscMatrix, to: &str, from: &str) -> f64 {
        m.get(
            chain.nuclide_index(to).unwrap(),
            chain.nuclide_index(from).unwrap(),
        )
    }

    #[test]
    fn reaction_rates_round_trip() {
        let mut rates = ReactionRates::new(&mini());
        assert_eq!((rates.n_nuclides, rates.n_reactions), (9, 3));
        assert!(rates.set("U238", "fission", 2.0));
        assert!(!rates.set("U239", "fission", 1.0));
        assert!(!rates.set("U238", "(n,2n)", 1.0));
        assert_eq!(rates.get("U238", "fission"), 2.0);
        assert_eq!(rates.get("U238", "(n,2n)"), 0.0);
        let i = rates.nuclide_index("Am241").unwrap();
        let j = rates.reaction_index("(n,pa)").unwrap();
        rates.set_by_index(i, j, 3.0);
        assert_eq!(rates.get_by_index(i, j), 3.0);
        assert_eq!(rates.get("Am241", "(n,pa)"), 3.0);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn reaction_index_does_not_alias_next_nuclide() {
        let rates = ReactionRates::new(&mini());
        rates.get_by_index(0, rates.n_reactions);
    }

    #[test]
    fn spontaneous_fission_is_loss_without_gain() {
        let chain = mini();
        let m = chain.decay_matrix();
        let lambda = std::f64::consts::LN_2 / 100.0;
        assert_eq!(entry(&chain, &m, "U238", "U238"), -lambda);
        assert_eq!(entry(&chain, &m, "Th234", "U238"), 0.75 * lambda);
        assert_eq!(entry(&chain, &m, "He4", "U238"), 0.75 * lambda);
    }

    #[test]
    fn proton_emission_counts_every_proton() {
        let chain = mini();
        let m = chain.decay_matrix();
        let lambda = std::f64::consts::LN_2 / 10.0;
        assert_eq!(entry(&chain, &m, "Xe135", "I135"), lambda);
        assert_eq!(entry(&chain, &m, "H1", "I135"), 2.0 * lambda);
        assert_eq!(m.nnz(), 6);
    }

    #[test]
    fn branched_reaction_is_lost_once() {
        let chain = mini();
        let mut rates = ReactionRates::new(&chain);
        rates.set("Am241", "(n,gamma)", 2.0);
        let m = chain.rxn_matrix(&rates, None);
        assert_eq!(entry(&chain, &m, "Am241", "Am241"), -2.0);
        assert_eq!(entry(&chain, &m, "Am242", "Am241"), 2.0 * 0.9);
        assert_eq!(entry(&chain, &m, "Am242_m1", "Am241"), 2.0 * 0.1);
        assert_eq!(m.nnz(), 3);
    }

    #[test]
    fn secondaries_are_produced_without_a_target() {
        let chain = mini();
        let mut rates = ReactionRates::new(&chain);
        rates.set("Am241", "(n,pa)", 4.0);
        let m = chain.rxn_matrix(&rates, None);
        assert_eq!(entry(&chain, &m, "H1", "Am241"), 4.0);
        assert_eq!(entry(&chain, &m, "He4", "Am241"), 4.0);
        assert_eq!(entry(&chain, &m, "Am241", "Am241"), -4.0);
        assert_eq!(reaction_secondaries("(n,3a)"), ["He4"; 3]);
        assert!(reaction_secondaries("(n,gamma)").is_empty());
    }

    #[test]
    fn fission_uses_default_or_supplied_yields() {
        let chain = mini();
        let mut rates = ReactionRates::new(&chain);
        rates.set("U238", "fission", 2.0);

        let m = chain.rxn_matrix(&rates, None);
        assert_eq!(entry(&chain, &m, "U238", "U238"), -2.0);
        assert_eq!(entry(&chain, &m, "I135", "U238"), 0.06 * 2.0);
        assert_eq!(m.nnz(), 2);

        let custom = HashMap::from([("U238".to_string(), vec![("Xe135".to_string(), 0.5)])]);
        let m = chain.rxn_matrix(&rates, Some(&custom));
        assert_eq!(entry(&chain, &m, "Xe135", "U238"), 1.0);
        assert_eq!(entry(&chain, &m, "I135", "U238"), 0.0);
    }

    #[test]
    fn full_matrix_is_decay_plus_reactions() {
        let chain = mini();
        let mut rates = ReactionRates::new(&chain);
        rates.set("U238", "fission", 2.0);
        let m = chain.form_matrix(&rates, None);
        let lambda = std::f64::consts::LN_2 / 100.0;
        assert_eq!(entry(&chain, &m, "U238", "U238"), -lambda - 2.0);
        assert_eq!(entry(&chain, &m, "Th234", "U238"), 0.75 * lambda);
        assert_eq!(entry(&chain, &m, "I135", "U238"), 0.06 * 2.0);
    }

    /// Reference values come from OpenMC 0.16.0 `Chain.decay_matrix`.
    #[test]
    fn casl_decay_matrix_matches_openmc() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let path = std::path::Path::new(&home).join("openmc/data/chain_casl_pwr.xml");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let chain = DepletionChain::from_xml_file(path).unwrap();
        let m = chain.decay_matrix();
        assert_eq!(m.nnz(), 278);
        assert_eq!(entry(&chain, &m, "U238", "U238"), -4.915972315831639e-18);
        assert_eq!(entry(&chain, &m, "Th234", "U238"), 4.9159696317107545e-18);
    }
}
