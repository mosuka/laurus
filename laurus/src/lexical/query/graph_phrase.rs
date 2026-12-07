//! Phrase query over a token graph, such as a quoted value through
//! multi-word synonyms (#1271).
//!
//! A quoted value whose analyzer emits alternatives of different lengths is
//! a graph of arcs, and every path through it is a phrase. Their number is
//! the product of the alternatives at each match, so [`GraphPhraseQuery`]
//! matches the graph itself instead of one phrase per path: each step of the
//! phrase matcher depends only on the previous matched position
//! (`next_in_window`), so the positions a path can reach are carried from
//! node to node along the arcs.
//!
//! The arcs can carry their tokens' boosts (Issue #1704), as Lucene's
//! `QueryBuilder::analyzeGraphPhrase` boosts each path's phrase by the
//! product of its tokens' boosts. The walk carries each path's product
//! along with its positions, so the paths are weighed without being listed:
//! the largest product over the graph multiplies the score, and a match
//! counts as the largest product of the paths completing at its anchor
//! divided by it.

#[cfg(test)]
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::marker::PhantomData;

use crate::error::{LaurusError, Result};
use crate::lexical::query::matcher::Matcher;
#[cfg(test)]
use crate::lexical::query::phrase::PhraseMatch;
use crate::lexical::query::phrase::{
    DEFAULT_TERM_POSITIONS_COST, PhraseStats, next_in_window, term_positions_cost,
};
use crate::lexical::query::scorer::{BM25Scorer, Scorer};
use crate::lexical::query::{HighlightTerm, Query, check_query_boost, is_valid_boost};
use crate::lexical::reader::{LexicalIndexReader, PostingIterator};

/// One arc of a phrase graph: any of `terms` spans the positions from node
/// `from` to node `to`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhraseArc {
    /// The node the arc leaves.
    pub from: u32,
    /// The node the arc reaches, after `from`.
    pub to: u32,
    /// The alternative terms, any of which matches the arc.
    pub terms: Vec<String>,
}

impl PhraseArc {
    /// Create an arc from `from` to `to` matching any of `terms`.
    pub fn new(from: u32, to: u32, terms: Vec<String>) -> Self {
        PhraseArc { from, to, terms }
    }
}

/// The arcs of `arcs` that lie on a path from node `first` to node `last`,
/// with the nodes renumbered from 0 in order and the arcs sorted by
/// `(from, to)`. Each `(from, to)` must appear once.
///
/// An arc no path uses, such as a dead end of a hand-built token stream, is
/// dropped. The result is empty when no path goes from `first` to `last`.
pub(crate) fn complete_paths(arcs: Vec<PhraseArc>, first: u32, last: u32) -> Vec<PhraseArc> {
    complete_paths_with_origins(arcs, first, last)
        .into_iter()
        .map(|(arc, _)| arc)
        .collect()
}

/// [`complete_paths`], with each arc it keeps paired with its `(from, to)`
/// before the nodes were renumbered, so that a caller can look up what it
/// keyed by the original nodes: the query parser's token boosts (Issue
/// #1701).
pub(crate) fn complete_paths_with_origins(
    mut arcs: Vec<PhraseArc>,
    first: u32,
    last: u32,
) -> Vec<(PhraseArc, (u32, u32))> {
    arcs.sort_by_key(|arc| (arc.from, arc.to));

    // Arcs only go forward, so one pass in each direction settles which
    // nodes a path from `first` reaches and which reach `last`.
    let mut reached = BTreeSet::from([first]);
    for arc in &arcs {
        if reached.contains(&arc.from) {
            reached.insert(arc.to);
        }
    }
    let mut reaching = BTreeSet::from([last]);
    for arc in arcs.iter().rev() {
        if reaching.contains(&arc.to) {
            reaching.insert(arc.from);
        }
    }
    arcs.retain(|arc| reached.contains(&arc.from) && reaching.contains(&arc.to));

    let nodes: BTreeMap<u32, u32> = arcs
        .iter()
        .flat_map(|arc| [arc.from, arc.to])
        .collect::<BTreeSet<u32>>()
        .into_iter()
        .zip(0..)
        .collect();
    arcs.into_iter()
        .map(|mut arc| {
            let origin = (arc.from, arc.to);
            arc.from = nodes[&arc.from];
            arc.to = nodes[&arc.to];
            (arc, origin)
        })
        .collect()
}

/// A phrase query whose positions form a graph: it matches where any path
/// through the graph matches as a [`PhraseQuery`](super::PhraseQuery) with
/// the same slop would.
///
/// The query parser builds one for a quoted value with two or more paths of
/// two or more positions, such as `"ml is"` with `ml` and `machine learning`
/// as synonyms. Each path is matched with the phrase matcher's rule, so the
/// documents matched are those that some path's phrase matches, but the
/// work grows with the arcs, not with the number of paths. A document gets
/// one phrase score, from the anchors where some path completes.
///
/// The parser gives each arc its tokens' largest boost (Issue #1704). The
/// score is then multiplied by the largest product of the arc boosts over
/// the paths, and each anchor counts as the largest product of the paths
/// completing there divided by it ([`arc_boosts`](Self::arc_boosts)).
///
/// Its matcher is two-phase (Issue #1936), as a phrase's: it moves over the
/// documents that hold, for every boundary between two neighboring nodes, a
/// term of an arc spanning it, and reads positions only on those where some
/// path has all its terms, each term's once. No match is found before the
/// search asks for one.
#[derive(Debug, Clone)]
pub struct GraphPhraseQuery {
    /// The field to search in.
    field: String,
    /// The arcs, sorted by `(from, to)`, over nodes `0..=last`.
    arcs: Vec<PhraseArc>,
    /// The last node, which every path ends at.
    last: u32,
    /// The boost factor for this query.
    boost: f32,
    /// The largest gap allowed after each position, as in `PhraseQuery`.
    slop: u32,
    /// Each arc's token boost, in the order of `arcs`, or `None` when every
    /// arc's is 1 (Issue #1704).
    arc_boosts: Option<Vec<f32>>,
    /// The largest product of the arc boosts over the paths, which
    /// multiplies the score; 1 without arc boosts.
    path_factor: f32,
    /// The graph's statistics, frozen by [`Query::rewrite`] against the
    /// whole index (Issue #579), as `PhraseQuery` freezes its own; `None`
    /// finds them from the reader the scorer is built on.
    stats: Option<PhraseStats>,
}

impl GraphPhraseQuery {
    /// Create a graph phrase over `arcs` as [`complete_paths`] returns them:
    /// nodes numbered from 0, sorted by `(from, to)`, every arc on a path
    /// from node 0 to the last node, and no arc straight from the first node
    /// to the last (a one-position path is a term, not a phrase).
    pub(crate) fn from_arcs<S: Into<String>>(field: S, arcs: Vec<PhraseArc>) -> Self {
        let last = arcs.iter().map(|arc| arc.to).max().unwrap_or(0);
        debug_assert!(!arcs.is_empty(), "a graph phrase needs arcs");
        debug_assert!(
            arcs.windows(2)
                .all(|pair| (pair[0].from, pair[0].to) < (pair[1].from, pair[1].to)),
            "arcs must be sorted by (from, to), each once: {arcs:?}"
        );
        debug_assert!(
            arcs.iter().all(|arc| arc.from < arc.to),
            "arcs must go forward: {arcs:?}"
        );
        debug_assert!(
            !arcs.iter().any(|arc| arc.from == 0 && arc.to == last),
            "a one-position path is a term: {arcs:?}"
        );
        debug_assert_eq!(
            complete_paths(arcs.clone(), 0, last),
            arcs,
            "arcs must be complete_paths' output"
        );

        GraphPhraseQuery {
            field: field.into(),
            arcs,
            last,
            boost: 1.0,
            slop: 0,
            arc_boosts: None,
            path_factor: 1.0,
            stats: None,
        }
    }

    /// Weigh each path by the product of its arcs' token boosts, `boosts`
    /// in the order of the arcs (Issue #1704). The largest product over the
    /// graph's paths multiplies the score, and a match counts as the largest
    /// product of the paths completing at its anchor divided by it, so the
    /// weights are in [0, 1]. The largest product comes from the graph, not
    /// from the documents, so a document matching only a lighter path
    /// scores below one matching the heaviest.
    pub(crate) fn with_arc_boosts(mut self, boosts: Vec<f32>) -> Self {
        debug_assert_eq!(boosts.len(), self.arcs.len(), "one boost per arc");
        if boosts.iter().all(|&boost| boost == 1.0) {
            self.arc_boosts = None;
            self.path_factor = 1.0;
            return self;
        }
        // Arcs are sorted by `from`, so every arc into a node comes before
        // the arcs leaving it.
        let mut best = vec![0.0_f32; self.last as usize + 1];
        best[0] = 1.0;
        for (arc, &boost) in self.arcs.iter().zip(&boosts) {
            let through = best[arc.from as usize] * boost;
            let reached = &mut best[arc.to as usize];
            *reached = reached.max(through);
        }
        self.path_factor = best[self.last as usize];
        self.arc_boosts = Some(boosts);
        self
    }

    /// Get each arc's token boost, in the order of [`arcs`](Self::arcs), or
    /// `None` when every arc's is 1.
    pub fn arc_boosts(&self) -> Option<&[f32]> {
        self.arc_boosts.as_deref()
    }

    /// Set the boost factor for this query.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Set the largest gap allowed after each position (0 = exact).
    pub fn with_slop(mut self, slop: u32) -> Self {
        self.slop = slop;
        self
    }

    /// Get the field name.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Get the arcs, sorted by `(from, to)`, over nodes from 0 to the last.
    pub fn arcs(&self) -> &[PhraseArc] {
        &self.arcs
    }

    /// Get the slop value.
    pub fn slop(&self) -> u32 {
        self.slop
    }

    /// Find the documents where some path matches, sorted by document ID,
    /// by the walk over every posting the matcher used before Issue #1936:
    /// the tests' reference for [`TwoPhaseGraphMatcher`].
    ///
    /// Each distinct term's postings are read once. A term missing from the
    /// index only drops its alternative, as in `PhraseQuery`.
    #[cfg(test)]
    pub(crate) fn find_matches(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<PhraseMatch>> {
        Ok(self
            .match_anchors::<()>(reader)?
            .into_iter()
            .map(|(doc_id, anchors)| {
                // `(u64, ())` is laid out as `u64`, so this collects in place.
                phrase_match(
                    doc_id,
                    anchors.into_iter().map(|(anchor, ())| anchor).collect(),
                )
            })
            .collect())
    }

    /// The matches of [`find_matches`](Self::find_matches), with each
    /// document's weighted phrase frequency: the sum, over its anchors, of
    /// the largest product of the paths completing there divided by the
    /// graph's largest (Issue #1704).
    #[cfg(test)]
    fn weighted_matches(&self, reader: &dyn LexicalIndexReader) -> Result<WeightedMatches> {
        let mut matches = Vec::new();
        let mut freqs = Vec::new();
        for (doc_id, anchors) in self.match_anchors::<f32>(reader)? {
            let freq = f32::frequency(&anchors, self.path_factor);
            freqs.push((doc_id, freq));
            matches.push(phrase_match(
                doc_id,
                anchors.into_iter().map(|(anchor, _)| anchor).collect(),
            ));
        }
        Ok((matches, freqs))
    }

    /// Per document where some path matches, sorted by document ID, the
    /// anchors where a path completes, sorted, each with the weight `W` of
    /// the paths completing there ([`complete_anchors`]).
    #[cfg(test)]
    fn match_anchors<W: PathWeight>(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<AnchorsByDoc<W>> {
        let boosts = self.arc_boosts.as_deref().unwrap_or(&[]);
        let mut terms: Vec<&str> = Vec::new();
        let mut term_ids: HashMap<&str, usize> = HashMap::new();
        let arc_terms: Vec<Vec<usize>> = self
            .arcs
            .iter()
            .map(|arc| {
                arc.terms
                    .iter()
                    .map(|term| {
                        *term_ids.entry(term.as_str()).or_insert_with(|| {
                            terms.push(term.as_str());
                            terms.len() - 1
                        })
                    })
                    .collect()
            })
            .collect();

        // Per candidate document, each term's sorted positions.
        let mut docs: HashMap<u64, Vec<Vec<u64>>> = HashMap::new();
        for (id, term) in terms.iter().enumerate() {
            let Some(mut iter) = reader.postings(&self.field, term)? else {
                continue;
            };
            while iter.next()? {
                let doc_id = iter.doc_id();
                if doc_id == u64::MAX {
                    break;
                }
                docs.entry(doc_id)
                    .or_insert_with(|| vec![Vec::new(); terms.len()])[id]
                    .extend(iter.positions()?);
            }
        }

        let mut matches = Vec::new();
        for (doc_id, mut positions) in docs {
            for term_positions in &mut positions {
                term_positions.sort_unstable();
                term_positions.dedup();
            }
            // Alternatives share positions when stacked (synonyms).
            let occurrences: Vec<Cow<'_, [u64]>> = arc_terms
                .iter()
                .map(|ids| match ids.as_slice() {
                    [id] => Cow::Borrowed(positions[*id].as_slice()),
                    ids => {
                        let mut merged: Vec<u64> = ids
                            .iter()
                            .flat_map(|&id| positions[id].iter().copied())
                            .collect();
                        merged.sort_unstable();
                        merged.dedup();
                        Cow::Owned(merged)
                    }
                })
                .collect();

            let anchors =
                complete_anchors::<_, W>(&self.arcs, boosts, self.last, &occurrences, self.slop);
            if !anchors.is_empty() {
                matches.push((doc_id, anchors));
            }
        }
        matches.sort_by_key(|&(doc_id, _)| doc_id);
        Ok(matches)
    }

    /// The graph's statistics: frozen ones, or else those of `reader`
    /// (Issue #579). The IDF is the largest sum of IDFs along a path, an
    /// arc's alternatives counting as one term of their largest document
    /// frequency, as in `PhraseQuery`. The document frequency is the
    /// largest, over the paths, of the smallest along the path: 0 exactly
    /// when no path has every arc's term in the index.
    fn statistics(&self, reader: &dyn LexicalIndexReader) -> Result<PhraseStats> {
        if let Some(stats) = self.stats {
            return Ok(stats);
        }
        let total_docs = reader.doc_count();
        // Each distinct term's (total frequency, document frequency), looked
        // up once; (0, 0) for a term the index lacks.
        let mut infos: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
        for term in self.arcs.iter().flat_map(|arc| arc.terms.iter()) {
            if !infos.contains_key(term.as_str()) {
                let info = reader
                    .term_info(&self.field, term)?
                    .map_or((0, 0), |info| (info.total_freq, info.doc_freq));
                infos.insert(term.as_str(), info);
            }
        }
        let arc_doc_freqs: Vec<u64> = self
            .arcs
            .iter()
            .map(|arc| {
                arc.terms
                    .iter()
                    .map(|term| infos[term.as_str()].1)
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let nodes = self.last as usize + 1;
        // Arcs are sorted by `from`, so every arc into a node comes before
        // the arcs leaving it: each node's best is final when its arcs out
        // are read. `None` marks a node no path reaches.
        let mut idf: Vec<Option<f32>> = vec![None; nodes];
        let mut doc_freq = vec![0_u64; nodes];
        idf[0] = Some(0.0);
        doc_freq[0] = u64::MAX;
        for (arc, &arc_doc_freq) in self.arcs.iter().zip(&arc_doc_freqs) {
            let Some(before) = idf[arc.from as usize] else {
                continue;
            };
            // A path through an arc with no term in the index matches
            // nothing, so it decides neither statistic.
            if arc_doc_freq == 0 {
                continue;
            }
            let through = before + BM25Scorer::compute_idf(arc_doc_freq, total_docs);
            let to = arc.to as usize;
            idf[to] = Some(idf[to].map_or(through, |best| best.max(through)));
            doc_freq[to] = doc_freq[to].max(doc_freq[arc.from as usize].min(arc_doc_freq));
        }
        // Checking a candidate reads, once each, the terms in the index of
        // the arcs on a path whose arcs all have a term in the index (Issue
        // #1936), as Lucene sums its terms' position costs; a segment
        // missing some of them reads fewer.
        let present: Vec<bool> = arc_doc_freqs.iter().map(|&freq| freq > 0).collect();
        let live = live_arcs(&self.arcs, self.last, &present);
        let read: BTreeSet<&str> = self
            .arcs
            .iter()
            .zip(&live)
            .filter(|&(_, &live)| live)
            .flat_map(|(arc, _)| arc.terms.iter().map(String::as_str))
            .filter(|term| infos[term].1 > 0)
            .collect();
        let mut match_cost = 0.0_f32;
        for term in read {
            let (total_freq, doc_freq) = infos[term];
            match_cost += term_positions_cost(total_freq, doc_freq);
        }
        let last = self.last as usize;
        Ok(PhraseStats {
            idf: idf[last].unwrap_or(0.0),
            doc_freq: if last == 0 { 0 } else { doc_freq[last] },
            match_cost,
        })
    }

    /// The frozen cost of checking a candidate's positions (see
    /// [`Matcher::match_cost`]), or `None` while the statistics are not
    /// frozen.
    fn match_cost(&self) -> Option<f32> {
        self.stats.map(|stats| stats.match_cost)
    }

    /// The graph's matcher (Issue #1936): moved to its first match, or with
    /// `approximate` not moved to a match, for a consumer that moves it in
    /// two phases.
    fn graph_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
        approximate: bool,
    ) -> Result<Box<dyn Matcher>> {
        fn made<W: PathWeight>(
            query: &GraphPhraseQuery,
            reader: &dyn LexicalIndexReader,
            approximate: bool,
        ) -> Result<Box<dyn Matcher>> {
            let mut matcher = TwoPhaseGraphMatcher::<W>::unpositioned(query, reader)?;
            if let Some(match_cost) = query.match_cost() {
                matcher.match_cost = match_cost;
            }
            if matcher.doc != u64::MAX {
                if approximate {
                    matcher.approximate_from(matcher.doc)?;
                } else {
                    matcher.seek_from(matcher.doc)?;
                }
            }
            Ok(Box::new(matcher))
        }
        if self.arc_boosts.is_some() {
            made::<f32>(self, reader, approximate)
        } else {
            made::<()>(self, reader, approximate)
        }
    }
}

/// A phrase match at `anchors`, sorted.
#[cfg(test)]
fn phrase_match(doc_id: u64, anchors: Vec<u64>) -> PhraseMatch {
    PhraseMatch {
        doc_id,
        phrase_freq: u32::try_from(anchors.len()).unwrap_or(u32::MAX),
        positions: anchors,
    }
}

/// Per matching document, sorted by document ID, its anchors where a path
/// completes, sorted, each with the weight `W` of the paths completing there.
#[cfg(test)]
type AnchorsByDoc<W> = Vec<(u64, Vec<(u64, W)>)>;

/// A weighted graph phrase's matches, and each matching document's weighted
/// phrase frequency, both sorted by document ID.
#[cfg(test)]
type WeightedMatches = (Vec<PhraseMatch>, Vec<(u64, f32)>);

/// What a path carries through [`complete_anchors`]: nothing for an
/// unweighted graph, so its walk is the plain one, or the product of its
/// arcs' boosts for a weighted one (Issue #1704).
trait PathWeight: Copy + std::fmt::Debug + Send + 'static {
    /// The weight of a path of no arcs.
    const ONE: Self;
    /// The weight after one more arc of `boost`.
    fn through(self, boost: f32) -> Self;
    /// The weight to keep of two paths that reach the same state.
    fn larger(self, other: Self) -> Self;
    /// The phrase frequency to score a document with, from its `anchors`
    /// where a path completes, in order: their number for an unweighted
    /// graph; for a weighted one, the sum of each anchor's largest product
    /// divided by the graph's, `factor`, at most 1 each (1 each when
    /// `factor` is not above 0), Issue #1704.
    fn frequency(anchors: &[(u64, Self)], factor: f32) -> f32;
}

impl PathWeight for () {
    const ONE: Self = ();
    fn through(self, _boost: f32) -> Self {}
    fn larger(self, _other: Self) -> Self {}
    fn frequency(anchors: &[(u64, Self)], _factor: f32) -> f32 {
        u32::try_from(anchors.len()).unwrap_or(u32::MAX) as f32
    }
}

impl PathWeight for f32 {
    const ONE: Self = 1.0;
    fn through(self, boost: f32) -> Self {
        self * boost
    }
    fn larger(self, other: Self) -> Self {
        self.max(other)
    }
    fn frequency(anchors: &[(u64, Self)], factor: f32) -> f32 {
        // With no path weighing more than 0, every score is 0 anyway.
        anchors
            .iter()
            .map(|&(_, product)| {
                if factor > 0.0 {
                    (product / factor).min(1.0)
                } else {
                    1.0
                }
            })
            .sum()
    }
}

/// The anchors (positions of a first term) from which some path through
/// `arcs` completes in one document, sorted, each with the weight of the
/// heaviest path completing there.
///
/// `occurrences` holds, per arc, the sorted positions of its terms. A path
/// anchors on any occurrence of its first arc, and each next arc must occur
/// where [`next_in_window`] finds it after the previous one, exactly as
/// `PhraseMatcher` checks one phrase. That step depends only on the previous
/// position, so the (anchor, previous position) pairs some path brings to a
/// node are enough to go on from it, whichever path brought them.
///
/// A weight `W` rides along with each pair ([`PathWeight`]): for `f32`, the
/// product of the path's arc boosts, `boosts` in the order of `arcs` (Issue
/// #1704). When two paths bring the same pair, the larger product is kept:
/// what follows depends only on the pair, and a boost of 0 or more keeps
/// the order of the products (max(a, b) × c = max(a × c, b × c)), so the
/// kept product is the largest of every path through the pair. For `()`,
/// nothing rides along and `boosts` is not read.
fn complete_anchors<O: AsRef<[u64]>, W: PathWeight>(
    arcs: &[PhraseArc],
    boosts: &[f32],
    last: u32,
    occurrences: &[O],
    slop: u32,
) -> Vec<(u64, W)> {
    let mut states: Vec<Vec<(u64, u64, W)>> = vec![Vec::new(); last as usize + 1];
    let mut settled = 0;
    for (i, (arc, occurrences)) in arcs.iter().zip(occurrences).enumerate() {
        let through = |weight: W| weight.through(boosts.get(i).copied().unwrap_or(1.0));
        let occurrences = occurrences.as_ref();
        let (before, after) = states.split_at_mut(arc.to as usize);
        let reached = &mut after[0];
        if arc.from == 0 {
            reached.extend(
                occurrences
                    .iter()
                    .map(|&position| (position, position, through(W::ONE))),
            );
            continue;
        }

        // Every arc into `from` came earlier, so its states are final.
        let states_at = &mut before[arc.from as usize];
        if arc.from != settled {
            settled = arc.from;
            states_at.sort_unstable_by_key(|&(anchor, previous, _)| (anchor, previous));
            states_at.dedup_by(|later, kept| {
                let same = (later.0, later.1) == (kept.0, kept.1);
                if same {
                    kept.2 = kept.2.larger(later.2);
                }
                same
            });
        }
        for &(anchor, previous, weight) in states_at.iter() {
            if let Some(position) = next_in_window(occurrences, previous, slop) {
                reached.push((anchor, position, through(weight)));
            }
        }
    }

    let mut anchors: Vec<(u64, W)> = states[last as usize]
        .iter()
        .map(|&(anchor, _, weight)| (anchor, weight))
        .collect();
    anchors.sort_unstable_by_key(|&(anchor, _)| anchor);
    anchors.dedup_by(|later, kept| {
        let same = later.0 == kept.0;
        if same {
            kept.1 = kept.1.larger(later.1);
        }
        same
    });
    anchors
}

/// Which of `arcs`, sorted by `from` over nodes `0..=last`, lie on a path
/// from node 0 to node `last` whose arcs are all `present`. Arcs only go
/// forward, so one pass in each direction settles it.
fn live_arcs(arcs: &[PhraseArc], last: u32, present: &[bool]) -> Vec<bool> {
    let nodes = last as usize + 1;
    let mut from_first = vec![false; nodes];
    from_first[0] = true;
    for (arc, &present) in arcs.iter().zip(present) {
        if present && from_first[arc.from as usize] {
            from_first[arc.to as usize] = true;
        }
    }
    let mut to_last = vec![false; nodes];
    to_last[last as usize] = true;
    for (arc, &present) in arcs.iter().zip(present).rev() {
        if present && to_last[arc.to as usize] {
            to_last[arc.from as usize] = true;
        }
    }
    arcs.iter()
        .zip(present)
        .map(|(arc, &present)| present && from_first[arc.from as usize] && to_last[arc.to as usize])
        .collect()
}

/// A graph phrase matcher in two phases (Issue #1936), as
/// `TwoPhasePhraseMatcher` matches a phrase.
///
/// A path crosses each boundary between two neighboring nodes through
/// exactly one arc, and [`complete_anchors`] extends a path only on an
/// occurrence of its next arc, so a match holds, for every boundary, a term
/// of an arc spanning it. The approximation is that conjunction: one posting
/// iterator per distinct term, and per boundary the terms of the arcs
/// spanning it, aligned the boundary with the fewest postings first. It is
/// weaker than "some path has all its terms" (arcs 0-1 `a`, 1-3 `b`, 0-2
/// `c`, 2-3 `d` agree on a document of `b` and `c` alone), so on a
/// document where the boundaries agree, a walk over the arcs that looks only
/// at which terms are on it, not at their positions, keeps such a document
/// from being checked.
///
/// A check reads each term's positions on the document once, however many
/// arcs or boundaries hold it, merges them per arc, and walks the graph with
/// [`complete_anchors`], so a match, its frequency and its weighted
/// frequency are what the walk over every posting gave before.
///
/// Only the arcs on a path from the first node to the last whose arcs all
/// have a term in the index take part; with none, the matcher is exhausted
/// when made and reads nothing.
#[derive(Debug)]
struct TwoPhaseGraphMatcher<W> {
    /// The graph's arcs, sorted by `(from, to)`.
    arcs: Vec<PhraseArc>,
    /// Each arc's token boost, in the order of `arcs`; empty when unweighted.
    boosts: Vec<f32>,
    /// The largest product of the arc boosts over the paths.
    path_factor: f32,
    /// The last node.
    last: u32,
    /// The largest gap allowed after each position.
    slop: u32,
    /// Per arc, its terms that have postings, by term id; empty for an arc
    /// on no path whose arcs all have a term in the index.
    arc_terms: Vec<Vec<usize>>,
    /// Per term id, its posting iterator while it is on a posting and the
    /// term is on an arc that takes part.
    postings: Vec<Option<Box<dyn PostingIterator>>>,
    /// Per term id, the document its iterator is on, or `u64::MAX` once it
    /// has none, so that a check reads no iterator's document.
    term_docs: Vec<u64>,
    /// Per boundary between node `k` and node `k + 1`, the term ids of the
    /// arcs spanning it.
    boundaries: Vec<Vec<usize>>,
    /// The order the boundaries are aligned in: the fewest postings first.
    order: Vec<usize>,
    /// Per term id, its positions in the document checked.
    term_buffers: Vec<Vec<u64>>,
    /// Per arc of several terms, their merged positions.
    arc_buffers: Vec<Vec<u64>>,
    /// Per node, whether the walk over the terms on a document reaches it.
    reached: Vec<bool>,
    /// The current match, or `u64::MAX` once there is none left. After an
    /// approximate move, a candidate or a lower bound of the next one, not
    /// confirmed.
    doc: u64,
    /// Whether `doc` is a confirmed match.
    confirmed: bool,
    /// Whether every boundary is on `doc`.
    aligned: bool,
    /// The current match's number of anchors; 0 while not confirmed.
    count: u32,
    /// The current match's frequency to score with; 0 while not confirmed.
    weight: f32,
    /// The postings of the boundary with the fewest: an upper bound on the
    /// graph's matches.
    cost: u64,
    /// The expected cost of checking a candidate's positions.
    match_cost: f32,
    /// What a path carries through the walk ([`PathWeight`]).
    path_weight: PhantomData<W>,
}

impl<W: PathWeight> TwoPhaseGraphMatcher<W> {
    /// The matcher of `query` with each live term's iterator on its first
    /// posting, on the first document of the boundary with the fewest, or
    /// with no document when no path's arcs all have a term in the index.
    fn unpositioned(query: &GraphPhraseQuery, reader: &dyn LexicalIndexReader) -> Result<Self> {
        let mut terms: Vec<&str> = Vec::new();
        let mut term_ids: HashMap<&str, usize> = HashMap::new();
        let arc_term_ids: Vec<Vec<usize>> = query
            .arcs
            .iter()
            .map(|arc| {
                arc.terms
                    .iter()
                    .map(|term| {
                        *term_ids.entry(term.as_str()).or_insert_with(|| {
                            terms.push(term.as_str());
                            terms.len() - 1
                        })
                    })
                    .collect()
            })
            .collect();

        // Each distinct term's postings, opened once.
        let mut postings: Vec<Option<Box<dyn PostingIterator>>> = Vec::with_capacity(terms.len());
        for term in &terms {
            let mut found = None;
            if let Some(mut iterator) = reader.postings(&query.field, term)?
                && iterator.next()?
                && iterator.doc_id() != u64::MAX
            {
                found = Some(iterator);
            }
            postings.push(found);
        }

        let present: Vec<bool> = arc_term_ids
            .iter()
            .map(|ids| ids.iter().any(|&term| postings[term].is_some()))
            .collect();
        let live = live_arcs(&query.arcs, query.last, &present);
        let arc_terms: Vec<Vec<usize>> = arc_term_ids
            .iter()
            .zip(&live)
            .map(|(ids, &live)| {
                if live {
                    ids.iter()
                        .copied()
                        .filter(|&term| postings[term].is_some())
                        .collect()
                } else {
                    Vec::new()
                }
            })
            .collect();
        // A term on no live arc is never read.
        let mut on_live_arc = vec![false; terms.len()];
        for &term in arc_terms.iter().flatten() {
            on_live_arc[term] = true;
        }
        for (posting, &live) in postings.iter_mut().zip(&on_live_arc) {
            if !live {
                *posting = None;
            }
        }
        let read_terms = on_live_arc.iter().filter(|&&live| live).count();
        let term_docs: Vec<u64> = postings
            .iter()
            .map(|posting| {
                posting
                    .as_ref()
                    .map_or(u64::MAX, |iterator| iterator.doc_id())
            })
            .collect();

        let matchable = live.iter().any(|&live| live);
        let boundaries: Vec<Vec<usize>> = if matchable {
            (0..query.last)
                .map(|boundary| {
                    let mut ids: Vec<usize> = query
                        .arcs
                        .iter()
                        .zip(&arc_terms)
                        .filter(|(arc, _)| arc.from <= boundary && boundary < arc.to)
                        .flat_map(|(_, ids)| ids.iter().copied())
                        .collect();
                    ids.sort_unstable();
                    ids.dedup();
                    ids
                })
                .collect()
        } else {
            Vec::new()
        };
        let boundary_cost = |ids: &[usize]| -> u64 {
            ids.iter()
                .filter_map(|&term| postings[term].as_ref())
                .map(|iterator| iterator.cost())
                .sum()
        };
        let mut order: Vec<usize> = (0..boundaries.len()).collect();
        order.sort_by_key(|&boundary| boundary_cost(&boundaries[boundary]));
        let cost = order
            .first()
            .map_or(0, |&boundary| boundary_cost(&boundaries[boundary]));
        let doc = match order.first() {
            Some(&boundary) => boundaries[boundary]
                .iter()
                .map(|&term| term_docs[term])
                .min()
                .unwrap_or(u64::MAX),
            None => u64::MAX,
        };

        Ok(TwoPhaseGraphMatcher {
            arcs: query.arcs.clone(),
            boosts: query.arc_boosts.clone().unwrap_or_default(),
            path_factor: query.path_factor,
            last: query.last,
            slop: query.slop,
            arc_terms,
            term_buffers: vec![Vec::new(); terms.len()],
            arc_buffers: vec![Vec::new(); query.arcs.len()],
            reached: vec![false; query.last as usize + 1],
            postings,
            term_docs,
            boundaries,
            order,
            doc,
            confirmed: false,
            aligned: false,
            count: 0,
            weight: 0.0,
            cost,
            match_cost: DEFAULT_TERM_POSITIONS_COST * read_terms as f32,
            path_weight: PhantomData,
        })
    }

    /// Move every term of `boundary` before `target` to `target` or past
    /// it, dropping the ones that run out, and return the smallest document
    /// the boundary's terms are on.
    fn advance_boundary(&mut self, boundary: usize, target: u64) -> Result<u64> {
        let mut doc = u64::MAX;
        for &term in &self.boundaries[boundary] {
            if self.term_docs[term] < target {
                let iterator = self.postings[term]
                    .as_mut()
                    .expect("a term on a posting has its iterator");
                if iterator.skip_to(target)? && iterator.doc_id() != u64::MAX {
                    self.term_docs[term] = iterator.doc_id();
                } else {
                    self.term_docs[term] = u64::MAX;
                    self.postings[term] = None;
                }
            }
            doc = doc.min(self.term_docs[term]);
        }
        Ok(doc)
    }

    /// Whether some path from the first node to the last has all its arcs
    /// with a term on `doc`, on which every boundary is: every term that
    /// takes part is then on `doc` or past it.
    fn path_present(&mut self, doc: u64) -> bool {
        self.reached.fill(false);
        self.reached[0] = true;
        for (arc, terms) in self.arcs.iter().zip(&self.arc_terms) {
            if self.reached[arc.from as usize]
                && terms.iter().any(|&term| self.term_docs[term] == doc)
            {
                self.reached[arc.to as usize] = true;
            }
        }
        self.reached[self.last as usize]
    }

    /// Move to the first match at or after `target`, or past the last one,
    /// writing the document, its confirmation and its frequencies only
    /// where it ends; the terms' iterators move as it goes.
    fn seek_from(&mut self, mut target: u64) -> Result<bool> {
        if !self.confirmed {
            // The boundaries are about to move off the document.
            self.aligned = false;
        }
        loop {
            if target == u64::MAX {
                self.doc = u64::MAX;
                self.unconfirm();
                return Ok(false);
            }
            // Move every boundary to `target` or past it; a boundary past it
            // moves the target, and the alignment starts over from there.
            let mut aligned = true;
            for index in 0..self.order.len() {
                let doc = self.advance_boundary(self.order[index], target)?;
                if doc != target {
                    target = doc;
                    aligned = false;
                    break;
                }
            }
            if !aligned {
                continue;
            }
            if self.path_present(target)
                && let Some((count, weight)) = self.frequency_at(target)?
            {
                self.doc = target;
                self.confirmed = true;
                self.aligned = true;
                self.count = count;
                self.weight = weight;
                return Ok(true);
            }
            target = target.saturating_add(1);
        }
    }

    /// Move the approximation to `target` or past it: each boundary once,
    /// the one with the fewest postings first. On the first boundary past
    /// `target`, stop there, on a lower bound of the next candidate, with
    /// the boundaries after it not moved. The document is not confirmed.
    fn approximate_from(&mut self, target: u64) -> Result<u64> {
        self.unconfirm();
        if target == u64::MAX {
            self.doc = u64::MAX;
            return Ok(u64::MAX);
        }
        for index in 0..self.order.len() {
            let doc = self.advance_boundary(self.order[index], target)?;
            if doc != target {
                self.doc = doc;
                return Ok(doc);
            }
        }
        self.doc = target;
        self.aligned = true;
        Ok(target)
    }

    /// Whether every boundary is on `doc`, moving the boundaries behind it
    /// there; a boundary that goes past it leaves `doc` as it is, a lower
    /// bound still.
    fn align_on_doc(&mut self) -> Result<bool> {
        if self.aligned {
            return Ok(true);
        }
        let target = self.doc;
        for index in 0..self.order.len() {
            if self.advance_boundary(self.order[index], target)? != target {
                return Ok(false);
            }
        }
        self.aligned = true;
        Ok(true)
    }

    /// The number of anchors and the frequency to score `doc` with, on
    /// which every boundary is, read from its positions, or `None` when no
    /// path completes there.
    fn frequency_at(&mut self, doc: u64) -> Result<Option<(u32, f32)>> {
        #[cfg(test)]
        crate::lexical::query::phrase::test_hooks::record_candidate_checked();
        for (term, buffer) in self.term_buffers.iter_mut().enumerate() {
            buffer.clear();
            if self.term_docs[term] == doc
                && let Some(iterator) = &self.postings[term]
            {
                iterator.positions_into(buffer)?;
                if !buffer.is_sorted() {
                    buffer.sort_unstable();
                }
                buffer.dedup();
            }
        }
        // Alternatives share positions when stacked (synonyms).
        for (arc, terms) in self.arc_terms.iter().enumerate() {
            if terms.len() > 1 {
                let merged = &mut self.arc_buffers[arc];
                merged.clear();
                for &term in terms {
                    merged.extend_from_slice(&self.term_buffers[term]);
                }
                merged.sort_unstable();
                merged.dedup();
            }
        }
        let occurrences: Vec<&[u64]> = self
            .arc_terms
            .iter()
            .enumerate()
            .map(|(arc, terms)| match terms.as_slice() {
                [] => &[][..],
                [term] => self.term_buffers[*term].as_slice(),
                _ => self.arc_buffers[arc].as_slice(),
            })
            .collect();
        let anchors =
            complete_anchors::<_, W>(&self.arcs, &self.boosts, self.last, &occurrences, self.slop);
        if anchors.is_empty() {
            return Ok(None);
        }
        let count = u32::try_from(anchors.len()).unwrap_or(u32::MAX);
        Ok(Some((count, W::frequency(&anchors, self.path_factor))))
    }

    /// Forget the current document's confirmation, its alignment and its
    /// frequencies.
    fn unconfirm(&mut self) {
        self.confirmed = false;
        self.aligned = false;
        self.count = 0;
        self.weight = 0.0;
    }
}

impl<W: PathWeight> Matcher for TwoPhaseGraphMatcher<W> {
    fn doc_id(&self) -> u64 {
        self.doc
    }

    fn next(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        self.seek_from(self.doc + 1)
    }

    /// Move to the first match at or after `target`. On a document not
    /// confirmed, at or past `target`, the search starts from that
    /// document.
    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.doc >= target && self.confirmed {
            return Ok(true);
        }
        self.seek_from(target.max(self.doc))
    }

    fn is_two_phase(&self) -> bool {
        true
    }

    fn approximate_next(&mut self) -> Result<u64> {
        if self.doc == u64::MAX {
            return Ok(u64::MAX);
        }
        self.approximate_from(self.doc + 1)
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.doc >= target {
            return Ok(self.doc);
        }
        self.approximate_from(target)
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        Ok(self.align_on_doc()? && self.path_present(self.doc))
    }

    fn matches(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        if !(self.align_on_doc()? && self.path_present(self.doc)) {
            return Ok(false);
        }
        match self.frequency_at(self.doc)? {
            Some((count, weight)) => {
                self.confirmed = true;
                self.count = count;
                self.weight = weight;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn match_cost(&self) -> f32 {
        self.match_cost
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn is_exhausted(&self) -> bool {
        self.doc == u64::MAX
    }

    /// The current match's number of anchors where a path completes.
    fn term_freq(&self) -> u64 {
        u64::from(self.count)
    }

    /// The current match's frequency to score with: its number of anchors,
    /// or for a weighted graph their weights (Issue #1704).
    fn weighted_term_freq(&self) -> f32 {
        self.weight
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Query for GraphPhraseQuery {
    /// The graph's two-phase matcher, moved to its first match, each match
    /// reporting its weighted phrase frequency for a weighted graph (Issue
    /// #1704, Issue #1936).
    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        self.graph_matcher(reader, false)
    }

    /// The graph's two-phase matcher, not moved to a match (Issue #1936).
    fn two_phase_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Option<Box<dyn Matcher>>> {
        Ok(Some(self.graph_matcher(reader, true)?))
    }

    /// The phrase's BM25 scorer, as `PhraseQuery`'s, with the graph's
    /// statistics, and the largest path product multiplied into the boost
    /// (Issue #1704). It needs none of the graph's matches.
    ///
    /// # Errors
    ///
    /// Returns an error when the arcs' terms, or the field's statistics or
    /// lengths, cannot be read.
    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        if reader.doc_count() == 0 {
            return Ok(Box::new(BM25Scorer::new(0, 0, 0, 1.0, 1, self.boost)));
        }
        Ok(Box::new(self.statistics(reader)?.scorer(
            reader,
            &self.field,
            self.boost * self.path_factor,
        )?))
    }

    /// Freeze the graph's statistics against `reader`, the whole index's
    /// reader, before a search splits by segment, as `PhraseQuery` does
    /// (Issue #579). A frozen query, or one rewritten against a reader that
    /// is not an inverted index's, stays as it is.
    fn rewrite(&self, reader: &dyn LexicalIndexReader) -> Result<Option<Box<dyn Query>>> {
        if self.stats.is_some() {
            return Ok(None);
        }
        if reader
            .as_any()
            .downcast_ref::<crate::lexical::index::inverted::reader::InvertedIndexReader>()
            .is_none()
        {
            return Ok(None);
        }
        let mut rewritten = self.clone();
        rewritten.stats = Some(self.statistics(reader)?);
        Ok(Some(Box::new(rewritten)))
    }

    /// Check the query's boost (Issue #1550), each arc's token boost, which
    /// must be finite and 0 or more, and the largest path product times the
    /// boost, which must stay finite (Issue #1704).
    fn validate_boosts(&self) -> Result<()> {
        check_query_boost(self.boost, || self.description())?;
        let Some(boosts) = &self.arc_boosts else {
            return Ok(());
        };
        for (arc, &boost) in self.arcs.iter().zip(boosts) {
            if !is_valid_boost(boost) {
                return Err(LaurusError::invalid_argument(format!(
                    "a graph phrase's token boost must be finite and at least 0, got {boost} \
                     for {:?}: {}",
                    arc.terms,
                    self.description()
                )));
            }
        }
        check_query_boost(self.boost * self.path_factor, || self.description())
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn description(&self) -> String {
        // An arc boost shows only when it is not 1, so an unweighted
        // query's description is the same as before arc boosts existed.
        let arcs = match &self.arc_boosts {
            None => describe_arcs(&self.arcs),
            Some(boosts) => {
                let arcs: Vec<String> = self
                    .arcs
                    .iter()
                    .zip(boosts)
                    .map(|(arc, &boost)| {
                        if boost == 1.0 {
                            describe_arc(arc)
                        } else {
                            format!("{}^{boost}", describe_arc(arc))
                        }
                    })
                    .collect();
                format!("[{}]", arcs.join(", "))
            }
        };
        format!(
            "GraphPhraseQuery(field:{}, arcs:{}, slop:{})",
            self.field, arcs, self.slop
        )
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.arcs.is_empty())
    }

    fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
        let terms: usize = self.arcs.iter().map(|arc| arc.terms.len()).sum();
        Ok(terms as u64 * 100) // Rough estimate, as for PhraseQuery
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn collect_positional_field_refs(&self, out: &mut std::collections::HashSet<String>) {
        // Every path has two or more positions.
        out.insert(self.field.clone());
    }

    fn collect_highlight_terms(&self, field: Option<&str>, out: &mut Vec<HighlightTerm>) {
        if field.is_none_or(|f| f == self.field) {
            out.push(HighlightTerm::GraphPhrase {
                arcs: self.arcs.clone(),
                slop: self.slop,
            });
        }
    }

    fn cache_key(&self) -> Option<String> {
        // Field + arcs + slop determine the matched set; the boost and the
        // arc boosts are score-only and excluded.
        Some(format!(
            "graph_phrase|{:?}|{}|{}",
            self.field,
            describe_arcs(&self.arcs),
            self.slop
        ))
    }
}

/// `arcs` as `[0-1 ["machine"], 0-2 ["ml"], ...]`.
fn describe_arcs(arcs: &[PhraseArc]) -> String {
    let arcs: Vec<String> = arcs.iter().map(describe_arc).collect();
    format!("[{}]", arcs.join(", "))
}

/// `arc` as `0-2 ["ml"]`.
fn describe_arc(arc: &PhraseArc) -> String {
    format!("{}-{} {:?}", arc.from, arc.to, arc.terms)
}

/// Graphs and paths for tests comparing a graph phrase with its paths.
#[cfg(test)]
pub(crate) mod test_support {
    use super::{PhraseArc, complete_paths};

    pub(crate) fn arc(from: u32, to: u32, terms: &[&str]) -> PhraseArc {
        PhraseArc::new(from, to, terms.iter().map(|t| t.to_string()).collect())
    }

    /// Every path from node 0 through `arcs`, as phrase positions.
    pub(crate) fn paths(arcs: &[PhraseArc]) -> Vec<Vec<Vec<String>>> {
        fn walk(
            node: u32,
            last: u32,
            arcs: &[PhraseArc],
            path: &mut Vec<Vec<String>>,
            paths: &mut Vec<Vec<Vec<String>>>,
        ) {
            if node == last {
                paths.push(path.clone());
                return;
            }
            for arc in arcs.iter().filter(|arc| arc.from == node) {
                path.push(arc.terms.clone());
                walk(arc.to, last, arcs, path, paths);
                path.pop();
            }
        }
        let last = arcs.iter().map(|arc| arc.to).max().unwrap();
        let mut paths = Vec::new();
        walk(0, last, arcs, &mut Vec::new(), &mut paths);
        paths
    }

    /// Reproducible pseudo-random numbers, without a dependency.
    pub(crate) struct Lcg(pub(crate) u64);

    impl Lcg {
        pub(crate) fn below(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % n
        }
    }

    /// The words of random texts and graphs. Texts never use "z", so an arc
    /// with it has a term missing from the index.
    pub(crate) const WORDS: &[&str] = &["a", "b", "c", "d", "z"];

    /// `count` texts of 2 to 10 words, without "z".
    pub(crate) fn random_texts(rng: &mut Lcg, count: usize) -> Vec<String> {
        (0..count)
            .map(|_| {
                let words: Vec<&str> = (0..2 + rng.below(9))
                    .map(|_| WORDS[rng.below(4) as usize])
                    .collect();
                words.join(" ")
            })
            .collect()
    }

    /// Random arcs over up to six nodes, cut to their complete paths, with
    /// no arc from the first node straight to the last.
    pub(crate) fn random_graph(rng: &mut Lcg) -> Option<Vec<PhraseArc>> {
        let last = 2 + rng.below(4) as u32;
        let mut arcs = Vec::new();
        for from in 0..last {
            for to in from + 1..=(from + 3).min(last) {
                if (from, to) == (0, last) || rng.below(2) == 0 {
                    continue;
                }
                let mut terms: Vec<String> = (0..1 + rng.below(2))
                    .map(|_| WORDS[rng.below(WORDS.len() as u64) as usize].to_string())
                    .collect();
                terms.sort();
                terms.dedup();
                arcs.push(PhraseArc::new(from, to, terms));
            }
        }
        let arcs = complete_paths(arcs, 0, last);
        (!arcs.is_empty()).then_some(arcs)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::{BTreeMap, BTreeSet, HashSet};
    use std::sync::Arc;

    use super::test_support::{Lcg, arc, paths, random_graph, random_texts};
    use super::*;
    use crate::analysis::analyzer::analyzer::Analyzer;
    use crate::analysis::analyzer::pipeline::PipelineAnalyzer;
    use crate::analysis::synonym::dictionary::SynonymDictionary;
    use crate::analysis::token_filter::synonym_graph::SynonymGraphFilter;
    use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
    use crate::data::Document;
    use crate::lexical::index::LexicalIndex;
    use crate::lexical::index::config::InvertedIndexConfig;
    use crate::lexical::index::inverted::InvertedIndex;
    use crate::lexical::query::phrase::PhraseMatcher;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    fn whitespace_analyzer() -> PipelineAnalyzer {
        PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
    }

    /// Stacks the synonym `groups` at index time, as the Engine does.
    fn stacking_analyzer(groups: &[&[&str]]) -> PipelineAnalyzer {
        let mut dict = SynonymDictionary::new(None).unwrap();
        for group in groups {
            dict.add_synonym_group(group.iter().map(|s| s.to_string()).collect());
        }
        whitespace_analyzer().add_filter(Arc::new(SynonymGraphFilter::new(dict, true)))
    }

    /// Index each text as one document of field `body`; doc ids follow the
    /// order of `texts`.
    fn index(analyzer: Arc<dyn Analyzer>, texts: &[&str]) -> Arc<dyn LexicalIndexReader> {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for text in texts {
            writer
                .add_document(Document::builder().add_text("body", *text).build())
                .unwrap();
        }
        writer.commit().unwrap();
        index.reader().unwrap()
    }

    /// What a quoted value matched before #1271: each path as a phrase of
    /// its own. Per matching document, the union of the paths' anchors.
    fn path_expansion(
        reader: &dyn LexicalIndexReader,
        arcs: &[PhraseArc],
        slop: u32,
    ) -> Vec<(u64, Vec<u64>)> {
        let mut by_doc: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
        for path in paths(arcs) {
            for found in PhraseMatcher::find_phrase_matches(reader, "body", &path, slop).unwrap() {
                by_doc
                    .entry(found.doc_id)
                    .or_default()
                    .extend(found.positions);
            }
        }
        by_doc
            .into_iter()
            .map(|(doc_id, anchors)| (doc_id, anchors.into_iter().collect()))
            .collect()
    }

    fn graph_matches(
        reader: &dyn LexicalIndexReader,
        arcs: &[PhraseArc],
        slop: u32,
    ) -> Vec<(u64, Vec<u64>)> {
        GraphPhraseQuery::from_arcs("body", arcs.to_vec())
            .with_slop(slop)
            .find_matches(reader)
            .unwrap()
            .into_iter()
            .map(|found| {
                assert_eq!(found.phrase_freq as usize, found.positions.len());
                (found.doc_id, found.positions)
            })
            .collect()
    }

    /// The graph walk matches exactly the documents, at exactly the anchors,
    /// that one phrase per path matches, at every slop, over positions laid
    /// out plainly and with stacked multi-word synonyms.
    #[test]
    fn graph_phrase_matches_the_union_of_its_paths() {
        let mut rng = Lcg(1271);
        let analyzers: [Arc<dyn Analyzer>; 2] = [
            Arc::new(whitespace_analyzer()),
            Arc::new(stacking_analyzer(&[&["a", "b c"], &["d", "c"]])),
        ];
        let mut compared = 0;
        let mut matched = 0;
        for round in 0..40 {
            let texts = random_texts(&mut rng, 12);
            let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            for analyzer in &analyzers {
                let reader = index(analyzer.clone(), &texts);
                for _ in 0..20 {
                    let Some(arcs) = random_graph(&mut rng) else {
                        continue;
                    };
                    for slop in 0..3 {
                        let expected = path_expansion(reader.as_ref(), &arcs, slop);
                        assert_eq!(
                            graph_matches(reader.as_ref(), &arcs, slop),
                            expected,
                            "round {round}, slop {slop}, arcs {arcs:?}, texts {texts:?}"
                        );
                        compared += 1;
                        matched += usize::from(!expected.is_empty());
                    }
                }
            }
        }
        assert!(compared > 1500, "only {compared} comparisons");
        assert!(
            matched > compared / 4,
            "only {matched} of {compared} matched"
        );
    }

    /// The greedy rule's misses are kept: `[a][b][c]~1` takes b@1 in
    /// "a b b x c" and then finds no c, though b@2 would have led to one.
    #[test]
    fn greedy_misses_match_phrase_query() {
        let reader = index(Arc::new(whitespace_analyzer()), &["a b b x c"]);
        let arcs = vec![
            arc(0, 1, &["a"]),
            arc(0, 2, &["d"]),
            arc(1, 2, &["b"]),
            arc(2, 3, &["c"]),
        ];
        assert!(graph_matches(reader.as_ref(), &arcs, 1).is_empty());
        assert_eq!(graph_matches(reader.as_ref(), &arcs, 2), vec![(0, vec![0])]);
        for slop in 0..3 {
            assert_eq!(
                graph_matches(reader.as_ref(), &arcs, slop),
                path_expansion(reader.as_ref(), &arcs, slop)
            );
        }
    }

    /// A term missing from the index drops only the paths through it.
    #[test]
    fn a_missing_term_drops_only_its_paths() {
        let reader = index(
            Arc::new(whitespace_analyzer()),
            &["new york is big", "big apple is big"],
        );
        let arcs = vec![
            arc(0, 1, &["new"]),
            arc(0, 2, &["huge"]),
            arc(1, 3, &["york"]),
            arc(2, 3, &["apple"]),
            arc(3, 4, &["is"]),
        ];
        assert_eq!(graph_matches(reader.as_ref(), &arcs, 0), vec![(0, vec![0])]);
    }

    /// With synonyms stacked at index time, "ml is fun" is stored as ml@0
    /// machine@0 learning@1 is@2: `[ml][is]` misses it and
    /// `[machine][learning][is]` finds it, both through one graph.
    #[test]
    fn paths_of_different_lengths_meet_on_flattened_positions() {
        let analyzer = stacking_analyzer(&[&["ml", "machine learning"]]);
        let reader = index(
            Arc::new(analyzer),
            &["ml is fun", "machine learning is fun", "learning is fun"],
        );
        let arcs = vec![
            arc(0, 1, &["machine"]),
            arc(0, 2, &["ml"]),
            arc(1, 2, &["learning"]),
            arc(2, 3, &["is"]),
        ];
        let found = graph_matches(reader.as_ref(), &arcs, 0);
        assert_eq!(found, path_expansion(reader.as_ref(), &arcs, 0));
        let docs: Vec<u64> = found.iter().map(|(doc_id, _)| *doc_id).collect();
        assert_eq!(docs, vec![0, 1]);
    }

    /// A chain is one path, so it matches as the `PhraseQuery` of its arcs.
    #[test]
    fn a_chain_matches_like_phrase_query() {
        let reader = index(
            Arc::new(whitespace_analyzer()),
            &["a big dog", "a large dog", "a very large dog", "a big cat"],
        );
        let arcs = vec![
            arc(0, 1, &["a"]),
            arc(1, 2, &["big", "large"]),
            arc(2, 3, &["dog"]),
        ];
        for slop in 0..3 {
            let phrase: Vec<(u64, Vec<u64>)> =
                PhraseMatcher::find_phrase_matches(reader.as_ref(), "body", &paths(&arcs)[0], slop)
                    .unwrap()
                    .into_iter()
                    .map(|found| (found.doc_id, found.positions))
                    .collect();
            assert_eq!(
                graph_matches(reader.as_ref(), &arcs, slop),
                phrase,
                "{slop}"
            );
        }
    }

    /// Arcs off every path from the first node to the last are dropped:
    /// one before the first node, a dead end, and one past the last node.
    #[test]
    fn complete_paths_keeps_only_arcs_on_a_path() {
        let arcs = vec![
            arc(4, 5, &["before"]),
            arc(5, 6, &["a"]),
            arc(5, 7, &["dead"]),
            arc(6, 8, &["b"]),
            arc(8, 9, &["after"]),
        ];
        assert_eq!(
            complete_paths(arcs.clone(), 5, 8),
            vec![arc(0, 1, &["a"]), arc(1, 2, &["b"])]
        );
        assert_eq!(complete_paths(arcs, 5, 7), vec![arc(0, 1, &["dead"])]);
        assert!(complete_paths(vec![arc(0, 1, &["a"]), arc(2, 3, &["b"])], 0, 3).is_empty());
    }

    fn ml_is() -> GraphPhraseQuery {
        GraphPhraseQuery::from_arcs(
            "body",
            vec![
                arc(0, 1, &["machine"]),
                arc(0, 2, &["ml"]),
                arc(1, 2, &["learning"]),
                arc(2, 3, &["is"]),
            ],
        )
    }

    #[test]
    fn query_surface() {
        let query = ml_is().with_slop(1).with_boost(2.0);
        assert_eq!(query.field(), "body");
        assert_eq!(query.slop(), 1);
        assert_eq!(query.boost(), 2.0);
        assert_eq!(
            query.description(),
            "GraphPhraseQuery(field:body, arcs:[0-1 [\"machine\"], 0-2 [\"ml\"], \
             1-2 [\"learning\"], 2-3 [\"is\"]], slop:1)"
        );

        // The boost changes the score only, so not the cache key.
        assert_eq!(query.cache_key(), ml_is().with_slop(1).cache_key());
        assert_ne!(query.cache_key(), ml_is().cache_key());

        let mut fields = HashSet::new();
        query.collect_positional_field_refs(&mut fields);
        assert_eq!(fields, HashSet::from(["body".to_string()]));

        let mut terms = Vec::new();
        query.collect_highlight_terms(Some("other"), &mut terms);
        assert!(terms.is_empty());
        query.collect_highlight_terms(Some("body"), &mut terms);
        match terms.as_slice() {
            [HighlightTerm::GraphPhrase { arcs, slop: 1 }] => assert_eq!(arcs, query.arcs()),
            other => panic!("expected one GraphPhrase, got {other:?}"),
        }
    }

    /// Matched documents score above zero, with the query's boost alone:
    /// the length boost of the longest path is gone (Issue #579), as a
    /// phrase's score has none in Lucene.
    #[test]
    fn matched_docs_score_with_the_query_boost() {
        let analyzer = stacking_analyzer(&[&["ml", "machine learning"]]);
        let reader = index(
            Arc::new(analyzer),
            &["ml is fun", "machine learning is fun", "fun is ml"],
        );
        let query = ml_is().with_boost(2.0);
        let (mut matcher, scorer) = query.matcher_scorer(reader.as_ref()).unwrap();
        assert_eq!(scorer.boost(), 2.0);

        let mut docs = Vec::new();
        while !matcher.is_exhausted() {
            let doc_id = matcher.doc_id();
            let freq = matcher.weighted_term_freq();
            assert!(scorer.score(doc_id, freq, None).unwrap() > 0.0, "{doc_id}");
            docs.push(doc_id);
            matcher.next().unwrap();
        }
        assert_eq!(docs, vec![0, 1]);
    }

    /// Every path from node 0 through `arcs`, as the indices of its arcs.
    fn path_arcs(arcs: &[PhraseArc]) -> Vec<Vec<usize>> {
        fn walk(
            node: u32,
            last: u32,
            arcs: &[PhraseArc],
            path: &mut Vec<usize>,
            paths: &mut Vec<Vec<usize>>,
        ) {
            if node == last {
                paths.push(path.clone());
                return;
            }
            for (i, arc) in arcs.iter().enumerate().filter(|(_, arc)| arc.from == node) {
                path.push(i);
                walk(arc.to, last, arcs, path, paths);
                path.pop();
            }
        }
        let last = arcs.iter().map(|arc| arc.to).max().unwrap();
        let mut paths = Vec::new();
        walk(0, last, arcs, &mut Vec::new(), &mut paths);
        paths
    }

    /// The product of a path's arc boosts, multiplied in path order as the
    /// walk does.
    fn path_product(path: &[usize], boosts: &[f32]) -> f32 {
        path.iter().fold(1.0, |product, &i| product * boosts[i])
    }

    /// Issue #1704: the weighted walk keeps, per anchor, exactly the largest
    /// product of the paths whose own phrase matches at that anchor, at every
    /// slop, and the query's factor is the largest product over the graph's
    /// paths, as listing every path would give them.
    #[test]
    fn the_weighted_walk_keeps_the_heaviest_path_at_each_anchor() {
        const BOOSTS: &[f32] = &[0.0, 0.5, 0.8, 1.0, 2.0];
        let mut rng = Lcg(1704);
        let analyzers: [Arc<dyn Analyzer>; 2] = [
            Arc::new(whitespace_analyzer()),
            Arc::new(stacking_analyzer(&[&["a", "b c"], &["d", "c"]])),
        ];
        let mut compared = 0;
        let mut weighed = 0;
        for round in 0..30 {
            let texts = random_texts(&mut rng, 12);
            let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            for analyzer in &analyzers {
                let reader = index(analyzer.clone(), &texts);
                for _ in 0..15 {
                    let Some(arcs) = random_graph(&mut rng) else {
                        continue;
                    };
                    let boosts: Vec<f32> = arcs
                        .iter()
                        .map(|_| BOOSTS[rng.below(BOOSTS.len() as u64) as usize])
                        .collect();
                    let paths = path_arcs(&arcs);
                    let factor = paths
                        .iter()
                        .map(|path| path_product(path, &boosts))
                        .fold(0.0, f32::max);
                    for slop in 0..3 {
                        let mut expected: BTreeMap<u64, BTreeMap<u64, f32>> = BTreeMap::new();
                        for path in &paths {
                            let positions: Vec<Vec<String>> =
                                path.iter().map(|&i| arcs[i].terms.clone()).collect();
                            let product = path_product(path, &boosts);
                            for found in PhraseMatcher::find_phrase_matches(
                                reader.as_ref(),
                                "body",
                                &positions,
                                slop,
                            )
                            .unwrap()
                            {
                                let anchors = expected.entry(found.doc_id).or_default();
                                for anchor in found.positions {
                                    let kept = anchors.entry(anchor).or_insert(product);
                                    *kept = kept.max(product);
                                }
                            }
                        }
                        let expected: Vec<(u64, Vec<(u64, f32)>)> = expected
                            .into_iter()
                            .map(|(doc_id, anchors)| (doc_id, anchors.into_iter().collect()))
                            .collect();

                        let query = GraphPhraseQuery::from_arcs("body", arcs.clone())
                            .with_slop(slop)
                            .with_arc_boosts(boosts.clone());
                        if query.arc_boosts().is_some() {
                            assert_eq!(query.path_factor, factor, "arcs {arcs:?} {boosts:?}");
                            weighed += 1;
                        }
                        let actual = query.match_anchors::<f32>(reader.as_ref()).unwrap();
                        assert_eq!(
                            actual, expected,
                            "round {round}, slop {slop}, arcs {arcs:?}, boosts {boosts:?}, \
                             texts {texts:?}"
                        );
                        compared += 1;
                    }
                }
            }
        }
        assert!(compared > 1000, "only {compared} comparisons");
        assert!(
            weighed > compared / 2,
            "only {weighed} of {compared} weighted"
        );
    }

    /// Issue #1704: with query-time synonyms weighed by `with_boost`, the
    /// document matching the original words' path scores above the one
    /// matching only the synonym's lighter path, which an unweighted graph
    /// phrase scores the same. Both documents are four words long, so their
    /// lengths, which a phrase's score reads (Issue #579), do not tell them
    /// apart.
    #[test]
    fn a_weighted_graph_phrase_ranks_the_heavier_path_first() {
        use crate::lexical::query::parser::LexicalQueryParser;

        let reader = index(
            Arc::new(whitespace_analyzer()),
            &["ml is so fun", "machine learning is fun"],
        );
        let scores = |boost: Option<f32>| {
            let mut dict = SynonymDictionary::new(None).unwrap();
            dict.add_synonym_group(vec!["ml".to_string(), "machine learning".to_string()]);
            let mut filter = SynonymGraphFilter::new(dict, true);
            if let Some(boost) = boost {
                filter = filter.with_boost(boost);
            }
            let analyzer = whitespace_analyzer().add_filter(Arc::new(filter));
            let query = LexicalQueryParser::new(Arc::new(analyzer))
                .with_default_field("body")
                .parse("\"ml is\"")
                .unwrap();
            let graph = query
                .as_any()
                .downcast_ref::<GraphPhraseQuery>()
                .unwrap_or_else(|| panic!("a graph phrase: {}", query.description()));
            assert_eq!(graph.arc_boosts().is_some(), boost.is_some());
            graph_scores(graph, reader.as_ref())
        };
        let unweighted = scores(None);
        assert_eq!(unweighted.len(), 2, "{unweighted:?}");
        assert_eq!(unweighted[0].1, unweighted[1].1, "{unweighted:?}");
        let weighted = scores(Some(0.8));
        assert_eq!(weighted.len(), 2, "{weighted:?}");
        assert!(
            weighted[1].1 < weighted[0].1,
            "machine learning is < ml is: {weighted:?}"
        );
        // The heaviest path, `ml is`, weighs 1, so its document's score
        // does not move.
        assert_eq!(
            weighted[0].1, unweighted[0].1,
            "{weighted:?} {unweighted:?}"
        );
    }

    /// Each matching document's score, from `matcher_scorer`, of the
    /// frequency its matcher reports, as a search scores it, checked to
    /// equal `scorer`'s.
    fn graph_scores(graph: &GraphPhraseQuery, reader: &dyn LexicalIndexReader) -> Vec<(u64, f32)> {
        let (mut matcher, scorer) = graph.matcher_scorer(reader).unwrap();
        let alone = graph.scorer(reader).unwrap();
        let mut scores = Vec::new();
        while !matcher.is_exhausted() {
            let doc_id = matcher.doc_id();
            let freq = matcher.weighted_term_freq();
            let score = scorer.score(doc_id, freq, None).unwrap();
            assert_eq!(
                alone.score(doc_id, freq, None).unwrap(),
                score,
                "doc {doc_id}"
            );
            scores.push((doc_id, score));
            matcher.next().unwrap();
        }
        scores
    }

    /// The `ml is` / `machine learning is` graph.
    fn ml_is_arcs() -> Vec<PhraseArc> {
        vec![
            arc(0, 1, &["machine"]),
            arc(0, 2, &["ml"]),
            arc(1, 2, &["learning"]),
            arc(2, 3, &["is"]),
        ]
    }

    /// Issue #1704: a uniform boost (a `boost` filter of 2) multiplies the
    /// score by the heaviest path's product, 8 for `machine learning is`,
    /// and weighs `ml is`, of product 4, at half.
    #[test]
    fn a_uniform_boost_multiplies_the_score_by_the_heaviest_path_product() {
        let reader = index(
            Arc::new(whitespace_analyzer()),
            &["ml is fun", "machine learning is fun"],
        );
        let unweighted = graph_scores(
            &GraphPhraseQuery::from_arcs("body", ml_is_arcs()),
            reader.as_ref(),
        );
        let weighted = graph_scores(
            &GraphPhraseQuery::from_arcs("body", ml_is_arcs()).with_arc_boosts(vec![2.0; 4]),
            reader.as_ref(),
        );
        assert_eq!(unweighted.len(), 2, "{unweighted:?}");
        assert_eq!(weighted.len(), 2, "{weighted:?}");
        assert_eq!(
            weighted[1].1,
            8.0 * unweighted[1].1,
            "{weighted:?} {unweighted:?}"
        );
        assert!(
            weighted[0].1 < 8.0 * unweighted[0].1,
            "ml is weighs half: {weighted:?} {unweighted:?}"
        );
        assert!(
            weighted[0].1 > unweighted[0].1,
            "{weighted:?} {unweighted:?}"
        );
    }

    /// The description shows the arc boosts that are not 1, and an
    /// unweighted query's description stays as before arc boosts.
    #[test]
    fn the_description_shows_the_arc_boosts_that_are_not_1() {
        assert_eq!(
            GraphPhraseQuery::from_arcs("body", ml_is_arcs())
                .with_arc_boosts(vec![0.72, 1.0, 0.64, 1.0])
                .description(),
            "GraphPhraseQuery(field:body, arcs:[0-1 [\"machine\"]^0.72, 0-2 [\"ml\"], \
             1-2 [\"learning\"]^0.64, 2-3 [\"is\"]], slop:0)"
        );
        assert_eq!(
            GraphPhraseQuery::from_arcs("body", ml_is_arcs())
                .with_arc_boosts(vec![1.0; 4])
                .description(),
            "GraphPhraseQuery(field:body, arcs:[0-1 [\"machine\"], 0-2 [\"ml\"], \
             1-2 [\"learning\"], 2-3 [\"is\"]], slop:0)"
        );
    }

    /// Issue #1704: an arc boost must be finite and 0 or more, and the
    /// largest path product times the boost must stay finite.
    #[test]
    fn validate_boosts_checks_the_arc_boosts() {
        let check = |boosts: [f32; 4]| {
            GraphPhraseQuery::from_arcs("body", ml_is_arcs())
                .with_arc_boosts(boosts.to_vec())
                .validate_boosts()
        };
        let mut wrong = Vec::new();
        for boosts in [
            [f32::NAN, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [1.0, 1.0, f32::INFINITY, 1.0],
            [1e30, 1.0, 1e30, 1.0],
        ] {
            if check(boosts).is_ok() {
                wrong.push(format!("accepted {boosts:?}"));
            }
        }
        for boosts in [[0.0, 0.5, 0.8, 1.0], [2.0, 2.0, 2.0, 2.0], [1.0; 4]] {
            if let Err(e) = check(boosts) {
                wrong.push(format!("rejected {boosts:?}: {e}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    /// Issue #579: a graph phrase scores with the phrase's BM25, with the
    /// largest sum of IDFs along a path: here `machine learning is`, of
    /// three terms, over `ml is`. A path through a term the index lacks
    /// decides nothing, though its other terms would weigh more: `absent
    /// zebra is` against `ml is`.
    #[test]
    fn a_graph_phrase_scores_with_its_heaviest_paths_idf() {
        let texts = [
            "ml is fun",
            "machine learning is fun",
            "ml was fun",
            "zebra is fun",
            "a filler",
            "b filler",
            "c filler",
            "d filler",
        ];
        let reader = index(Arc::new(whitespace_analyzer()), &texts);
        let idf = |term: &str| {
            let doc_freq = reader
                .term_info("body", term)
                .unwrap()
                .map_or(0, |info| info.doc_freq);
            BM25Scorer::compute_idf(doc_freq, reader.doc_count())
        };
        let longer = idf("machine") + idf("learning") + idf("is");
        let shorter = idf("ml") + idf("is");
        let unmatchable = idf("zebra") + idf("is");
        assert!(longer > shorter, "{longer} {shorter}");
        assert!(unmatchable > shorter, "{unmatchable} {shorter}");

        let lengths = reader.field_lengths("body").unwrap().expect("lengths");
        let avg = reader.field_statistics("body").unwrap().avg_field_length as f32;
        let check = |arcs: Vec<PhraseArc>, phrase_idf: f32, docs: Vec<u64>| {
            let scores = graph_scores(&GraphPhraseQuery::from_arcs("body", arcs), reader.as_ref());
            assert_eq!(scores.iter().map(|&(doc, _)| doc).collect::<Vec<_>>(), docs);
            for &(doc_id, score) in &scores {
                let len = lengths.get(doc_id).unwrap() as f32;
                let norm = 1.0 - 0.75 + 0.75 * (len / avg);
                let want = phrase_idf * 2.2 / (1.0 + 1.2 * norm);
                assert!(
                    (score - want).abs() <= 1e-5 * want,
                    "doc {doc_id}: {score} against {want}"
                );
            }
        };
        check(ml_is_arcs(), longer, vec![0, 1]);
        check(
            vec![
                arc(0, 1, &["absent"]),
                arc(0, 2, &["ml"]),
                arc(1, 2, &["zebra"]),
                arc(2, 3, &["is"]),
            ],
            shorter,
            vec![0],
        );
    }

    /// Issue #579: a graph phrase's statistics, frozen against the whole
    /// index, keep its IDF alike in every segment. The heavier path's terms,
    /// `machine learning`, are in the first segment only: a segment's own
    /// view would take `ml is` as the heaviest path in the second, and score
    /// the two identical `ml is so fun` documents differently. Every
    /// document is four words long, so the segments' average lengths are
    /// the same.
    #[test]
    fn a_graph_phrase_scores_alike_in_every_segment() {
        use crate::lexical::index::inverted::searcher::InvertedIndexSearcher;
        use crate::lexical::query::collector::{Collector, TopDocsCollector};

        let storage = Arc::new(crate::storage::memory::MemoryStorage::new(
            crate::storage::memory::MemoryStorageConfig::default(),
        ));
        let config = crate::lexical::index::config::InvertedIndexConfig {
            analyzer: Arc::new(whitespace_analyzer()),
            ..Default::default()
        };
        let index =
            crate::lexical::index::inverted::InvertedIndex::create(storage, config).unwrap();
        let segments: [&[&str]; 2] = [
            &[
                "ml is so fun",
                "machine learning is fun",
                "a b c d",
                "e f g h",
            ],
            &["ml is so fun", "i j k l", "m n o p", "q r s t"],
        ];
        for texts in segments {
            let mut writer = index.writer().unwrap();
            for text in texts {
                writer
                    .add_document(
                        crate::data::Document::builder()
                            .add_text("body", *text)
                            .build(),
                    )
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        let hits = InvertedIndexSearcher::from_arc(index.reader().unwrap())
            .search_with_collector(
                Box::new(GraphPhraseQuery::from_arcs("body", ml_is_arcs())),
                TopDocsCollector::new(10),
            )
            .unwrap()
            .results();
        let score_of = |doc_id: u64| {
            hits.iter()
                .find(|hit| hit.doc_id == doc_id)
                .unwrap_or_else(|| panic!("doc {doc_id} in {hits:?}"))
                .score
        };
        assert_eq!(hits.len(), 3, "{hits:?}");
        assert_eq!(score_of(0), score_of(4), "{hits:?}");
    }

    // Issue #1936: a graph phrase matched in two phases.

    use crate::lexical::query::boolean::BooleanQuery;
    use crate::lexical::query::phrase::term_positions_cost;
    use crate::lexical::query::phrase::test_hooks::candidates_checked;
    use crate::lexical::query::phrase::tests::CountingReader;
    use crate::lexical::query::term::TermQuery;

    /// Issue #1936: the graph's matches by the walk over every posting
    /// (`match_anchors`): per matching document, its phrase frequency and
    /// the frequency its scorer scores.
    fn reference_matches(
        query: &GraphPhraseQuery,
        reader: &dyn LexicalIndexReader,
    ) -> Vec<(u64, u32, f32)> {
        if query.arc_boosts.is_some() {
            let (matches, freqs) = query.weighted_matches(reader).unwrap();
            matches
                .iter()
                .zip(freqs)
                .map(|(found, (_, freq))| (found.doc_id, found.phrase_freq, freq))
                .collect()
        } else {
            query
                .find_matches(reader)
                .unwrap()
                .iter()
                .map(|found| (found.doc_id, found.phrase_freq, found.phrase_freq as f32))
                .collect()
        }
    }

    /// Issue #1936: a graph phrase over `arcs` with a random slop and, half
    /// of the time, random arc boosts, 0 among them.
    fn random_graph_query(rng: &mut Lcg, arcs: Vec<PhraseArc>) -> GraphPhraseQuery {
        let boosts: Vec<f32> = arcs
            .iter()
            .map(|_| [0.0, 0.5, 1.0, 2.0][rng.below(4) as usize])
            .collect();
        let mut query = GraphPhraseQuery::from_arcs("body", arcs).with_slop(rng.below(4) as u32);
        if rng.below(2) == 0 {
            query = query.with_arc_boosts(boosts);
        }
        query
    }

    /// Issue #1936: whether `matcher`, after a move that returned `moved`,
    /// is on `want` with its frequency and the bits of its weighted
    /// frequency, or past the last match when `want` is `None`.
    pub(crate) fn landed_on(
        matcher: &dyn Matcher,
        want: Option<(u64, u32, f32)>,
        moved: bool,
    ) -> bool {
        match want {
            None => !moved && matcher.doc_id() == u64::MAX,
            Some((doc, count, weight)) => {
                moved
                    && matcher.doc_id() == doc
                    && matcher.term_freq() == u64::from(count)
                    && matcher.weighted_term_freq().to_bits() == weight.to_bits()
            }
        }
    }

    /// Issue #1936: what `matcher`, made on its first match and moved by a
    /// random mix of `next` and `skip_to`, got wrong against `reference`.
    pub(crate) fn confirmed_moves_disagree(
        matcher: &mut dyn Matcher,
        reference: &[(u64, u32, f32)],
        rng: &mut Lcg,
    ) -> Option<String> {
        let first = |from: u64| reference.iter().find(|found| found.0 >= from).copied();
        let made = matcher.doc_id();
        if !landed_on(&*matcher, first(0), made != u64::MAX) {
            return Some(format!("made on {made}, want {:?}", first(0)));
        }
        for _ in 0..40 {
            let doc = matcher.doc_id();
            if doc == u64::MAX {
                return None;
            }
            let (want, moved, what) = if rng.below(2) == 0 {
                (
                    first(doc + 1),
                    matcher.next().unwrap(),
                    format!("next from {doc}"),
                )
            } else {
                let target = doc + rng.below(6);
                let moved = matcher.skip_to(target).unwrap();
                (
                    first(target.max(doc)),
                    moved,
                    format!("skip_to({target}) from {doc}"),
                )
            };
            if !landed_on(&*matcher, want, moved) {
                return Some(format!(
                    "{what}: on {} ({}, {}), want {want:?}",
                    matcher.doc_id(),
                    matcher.term_freq(),
                    matcher.weighted_term_freq()
                ));
            }
        }
        None
    }

    /// Issue #1936: drive the two-phase `matcher`, not moved to a match,
    /// through 40 random moves against `reference`, its matches with their
    /// frequencies: an approximate move lands at or past its target and
    /// never past the next match; `approximation_on_doc` and `matches` move
    /// no document; `approximation_on_doc` is true on every match, and what
    /// `candidate` says when it is given; `matches` is true exactly on a
    /// match, with its frequencies; `next` and `skip_to` land on the next
    /// match, whatever the state they start from. Returns the moves made,
    /// or the first that disagrees.
    pub(crate) fn two_phase_moves_disagree(
        matcher: &mut dyn Matcher,
        reference: &[(u64, u32, f32)],
        candidate: Option<&dyn Fn(u64) -> bool>,
        rng: &mut Lcg,
    ) -> std::result::Result<usize, String> {
        let first = |from: u64| reference.iter().find(|found| found.0 >= from).copied();
        let bound = |from: u64| first(from).map_or(u64::MAX, |found| found.0);
        let mut moves = 0;
        for step in 0..40 {
            let doc = matcher.doc_id();
            if doc == u64::MAX {
                break;
            }
            moves += 1;
            let fault = match rng.below(6) {
                0 => {
                    let got = matcher.approximate_next().unwrap();
                    (got <= doc || got > bound(doc + 1) || got != matcher.doc_id())
                        .then(|| format!("approximate_next from {doc} to {got}"))
                }
                1 => {
                    let target = doc.saturating_sub(2) + rng.below(6);
                    let got = matcher.approximate_advance(target).unwrap();
                    let right = if doc >= target {
                        got == doc
                    } else {
                        got >= target && got <= bound(target)
                    };
                    (!right || got != matcher.doc_id())
                        .then(|| format!("approximate_advance({target}) from {doc} to {got}"))
                }
                2 => {
                    let on = matcher.approximation_on_doc().unwrap();
                    ((!on && bound(doc) == doc)
                        || candidate.is_some_and(|candidate| candidate(doc) != on)
                        || matcher.doc_id() != doc)
                        .then(|| format!("approximation_on_doc on {doc}: {on}"))
                }
                3 => {
                    let found = matcher.matches().unwrap();
                    let want = first(doc).filter(|found| found.0 == doc);
                    let right = matcher.doc_id() == doc
                        && match want {
                            None => !found,
                            Some(_) => landed_on(&*matcher, want, found),
                        };
                    (!right).then(|| format!("matches on {doc}: {found}"))
                }
                4 => {
                    let moved = matcher.next().unwrap();
                    (!landed_on(&*matcher, first(doc + 1), moved))
                        .then(|| format!("next from {doc} to {}", matcher.doc_id()))
                }
                _ => {
                    let target = doc.saturating_sub(2) + rng.below(6);
                    let moved = matcher.skip_to(target).unwrap();
                    (!landed_on(&*matcher, first(target.max(doc)), moved))
                        .then(|| format!("skip_to({target}) from {doc} to {}", matcher.doc_id()))
                }
            };
            if let Some(fault) = fault {
                return Err(format!("step {step}: {fault}"));
            }
        }
        Ok(moves)
    }

    /// Issue #1936: a graph phrase's matcher lands on the matches the walk
    /// over every posting finds, with the same frequency and the same bits
    /// of the weighted frequency, under a random mix of `next` and
    /// `skip_to`, on random graphs, slops and arc boosts (0 among them),
    /// with or without synonyms stacked at index time, read through a
    /// reader that fails on a misuse of its posting iterators.
    #[test]
    fn a_graph_phrase_matches_as_the_walk_over_every_posting() {
        let mut rng = Lcg(1936);
        let mut graphs = 0;
        for case in 0..120 {
            let texts = random_texts(&mut rng, 40);
            let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            // Every other case stacks synonyms at index time.
            let analyzer: Arc<dyn Analyzer> = if case % 2 == 0 {
                Arc::new(whitespace_analyzer())
            } else {
                Arc::new(stacking_analyzer(&[&["a", "b c"], &["d", "c"]]))
            };
            let reader = index(analyzer, &texts);
            for _ in 0..4 {
                let Some(arcs) = random_graph(&mut rng) else {
                    continue;
                };
                let query = random_graph_query(&mut rng, arcs);
                let reference = reference_matches(&query, reader.as_ref());
                let counting = CountingReader::new(reader.clone());
                let mut matcher = query.matcher(&counting).unwrap();
                if let Some(fault) =
                    confirmed_moves_disagree(matcher.as_mut(), &reference, &mut rng)
                {
                    panic!("case {case}, {}: {fault}", query.description());
                }
                graphs += 1;
            }
        }
        assert!(graphs > 200, "{graphs} graphs");
    }

    /// Issue #1936: a graph phrase gives a two-phase matcher, not moved to a
    /// match, which follows the two-phase contract under a random mix of
    /// moves: an approximate move lands at or past its target and never
    /// past the next match; `approximation_on_doc` and `matches` move no
    /// document, and `matches` is true exactly on a match, with its
    /// frequencies; `next` and `skip_to` land on the next match, whatever
    /// the state they start from. Every other case stacks synonyms at
    /// index time.
    #[test]
    fn a_graph_phrase_two_phase_matcher_follows_the_contract() {
        let mut rng = Lcg(19361);
        let mut moves = 0;
        for case in 0..120 {
            let texts = random_texts(&mut rng, 40);
            let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            // Every other case stacks synonyms at index time.
            let analyzer: Arc<dyn Analyzer> = if case % 2 == 0 {
                Arc::new(whitespace_analyzer())
            } else {
                Arc::new(stacking_analyzer(&[&["a", "b c"], &["d", "c"]]))
            };
            let reader = index(analyzer, &texts);
            for _ in 0..4 {
                let Some(arcs) = random_graph(&mut rng) else {
                    continue;
                };
                let query = random_graph_query(&mut rng, arcs);
                let reference = reference_matches(&query, reader.as_ref());
                let counting = CountingReader::new(reader.clone());
                let mut matcher = query
                    .two_phase_matcher(&counting)
                    .unwrap()
                    .unwrap_or_else(|| panic!("{}: no two-phase matcher", query.description()));
                assert!(matcher.is_two_phase(), "{}", query.description());
                match two_phase_moves_disagree(matcher.as_mut(), &reference, None, &mut rng) {
                    Ok(made) => moves += made,
                    Err(fault) => panic!("case {case}, {}: {fault}", query.description()),
                }
            }
        }
        assert!(moves > 2_000, "{moves} moves");
    }

    /// Issue #1936: a graph phrase reads each term's positions once per
    /// candidate it checks that holds the term, however many arcs or
    /// boundaries hold it: `e` spans two boundaries, `a` is on two arcs. Its
    /// candidates are the documents where some path has all its terms, 0,
    /// 1, 2 and 5; it reads none of the others. The walk over every posting
    /// read every document of every term.
    #[test]
    fn a_graph_phrase_reads_each_term_once_per_checked_candidate() {
        let texts = ["a b a", "e a", "a b c", "e c", "b c d", "c a e"];
        let reader = index(Arc::new(whitespace_analyzer()), &texts);
        let query = GraphPhraseQuery::from_arcs(
            "body",
            vec![
                arc(0, 1, &["a"]),
                arc(0, 2, &["e"]),
                arc(1, 2, &["b"]),
                arc(2, 3, &["a"]),
            ],
        );
        let counting = CountingReader::new(reader);
        let before = candidates_checked();
        let mut matcher = query.matcher(&counting).unwrap();
        let mut found = Vec::new();
        while matcher.doc_id() != u64::MAX {
            found.push(matcher.doc_id());
            if !matcher.next().unwrap() {
                break;
            }
        }
        assert_eq!(found, vec![0, 1]);
        assert_eq!(candidates_checked() - before, 4, "candidates checked");
        for (term, reads) in [("a", 4), ("b", 2), ("e", 2)] {
            assert_eq!(counting.reads(term), reads, "reads of {term}");
        }
    }

    /// Issue #1936: the graph 0-1 `x`, 1-3 `y`, 0-2 `w`, 2-3 `z`, whose
    /// boundaries agree on "t y w" though no path matches there.
    fn crossing_graph() -> GraphPhraseQuery {
        GraphPhraseQuery::from_arcs(
            "body",
            vec![
                arc(0, 1, &["x"]),
                arc(0, 2, &["w"]),
                arc(1, 3, &["y"]),
                arc(2, 3, &["z"]),
            ],
        )
    }

    /// Issue #1936: inside a conjunction, an exclusion and a disjunction in
    /// a conjunction, the graph phrase checks exactly the documents that
    /// hold the other clause and all the terms of one of its paths (0, 1
    /// and 5), not "t y w", whose boundaries agree but where no path has
    /// all its terms, and the results are the brute force's. The
    /// disjunction's other term, `u`, is in the index but in no document
    /// with `t`.
    #[test]
    fn a_graph_phrase_checks_only_where_every_clause_agrees() {
        let texts = ["t x y", "t w z", "t y w", "t x", "x y", "t y x", "u x y"];
        let reader = index(Arc::new(whitespace_analyzer()), &texts);
        let term = |word: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", word)) };
        let and = {
            let mut query = BooleanQuery::new();
            query.add_must(term("t"));
            query.add_must(Box::new(crossing_graph()));
            query
        };
        let and_not = {
            let mut query = BooleanQuery::new();
            query.add_must(term("t"));
            query.add_must_not(Box::new(crossing_graph()));
            query
        };
        let or_in_and = {
            let mut or = BooleanQuery::new();
            or.add_should(term("u"));
            or.add_should(Box::new(crossing_graph()));
            let mut query = BooleanQuery::new();
            query.add_must(term("t"));
            query.add_must(Box::new(or));
            query
        };
        for (label, query, want) in [
            ("AND", and, vec![0, 1]),
            ("AND NOT", and_not, vec![2, 3, 5]),
            ("OR in AND", or_in_and, vec![0, 1]),
        ] {
            let before = candidates_checked();
            let mut matcher = query.matcher(reader.as_ref()).unwrap();
            let mut found = Vec::new();
            while matcher.doc_id() != u64::MAX {
                found.push(matcher.doc_id());
                if !matcher.next().unwrap() {
                    break;
                }
            }
            assert_eq!(found, want, "{label}");
            assert_eq!(
                candidates_checked() - before,
                3,
                "{label}: candidates checked"
            );
        }
    }

    /// Issue #1936: a graph phrase written first in a conjunction whose
    /// other term is never in a document with the graph's terms reads no
    /// positions, neither when the matcher is made nor afterwards.
    #[test]
    fn a_graph_phrase_in_a_conjunction_reads_no_positions_when_made() {
        let texts = ["x y", "w z", "x y w z", "lone c", "lone d"];
        let reader = index(Arc::new(whitespace_analyzer()), &texts);
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(crossing_graph()));
        query.add_must(Box::new(TermQuery::new("body", "lone")));
        let counting = CountingReader::new(reader);
        let mut matcher = query.matcher(&counting).unwrap();
        while matcher.doc_id() != u64::MAX && matcher.next().unwrap() {}
        for term in ["x", "y", "w", "z"] {
            assert_eq!(counting.reads(term), 0, "reads of {term}");
        }
    }

    /// Issue #1936: `rewrite` freezes a graph phrase's match cost, the sum
    /// of its distinct terms' position costs, as Lucene sums its terms'
    /// costs; a term missing from the index costs nothing.
    #[test]
    fn a_graph_phrase_freezes_its_match_cost() {
        let texts = ["x y x y x", "w z", "x y", "t w z w"];
        let reader = index(Arc::new(whitespace_analyzer()), &texts);
        let query = GraphPhraseQuery::from_arcs(
            "body",
            vec![
                arc(0, 1, &["x"]),
                arc(0, 2, &["w", "missing"]),
                arc(1, 3, &["y"]),
                arc(2, 3, &["z"]),
            ],
        );
        let rewritten = query.rewrite(reader.as_ref()).unwrap().expect("rewritten");
        let matcher = rewritten
            .two_phase_matcher(reader.as_ref())
            .unwrap()
            .expect("a two-phase matcher");
        let want: f32 = ["w", "x", "y", "z"]
            .iter()
            .map(|term| {
                let info = reader.term_info("body", term).unwrap().unwrap();
                term_positions_cost(info.total_freq, info.doc_freq)
            })
            .sum();
        assert_eq!(matcher.match_cost(), want);
    }

    /// Issue #1936: a graph phrase with no path whose arcs all have a term
    /// in the index is exhausted when made and reads nothing: every path of
    /// the first graph has the missing `z`, and the second has a boundary
    /// whose only term is `z`.
    #[test]
    fn a_graph_phrase_with_no_path_in_the_index_reads_nothing() {
        let texts = ["b c d", "c b", "a b", "a c b"];
        let reader = index(Arc::new(whitespace_analyzer()), &texts);
        let graphs = [
            vec![
                arc(0, 1, &["z"]),
                arc(0, 2, &["c"]),
                arc(1, 3, &["b"]),
                arc(2, 3, &["z"]),
            ],
            vec![arc(0, 1, &["a"]), arc(1, 2, &["z"]), arc(2, 3, &["b"])],
        ];
        for arcs in graphs {
            let query = GraphPhraseQuery::from_arcs("body", arcs);
            let counting = CountingReader::new(reader.clone());
            let matcher = query.matcher(&counting).unwrap();
            assert!(matcher.is_exhausted(), "{}", query.description());
            let approximate = query
                .two_phase_matcher(&counting)
                .unwrap()
                .expect("a two-phase matcher");
            assert_eq!(approximate.doc_id(), u64::MAX, "{}", query.description());
            for term in ["a", "b", "c"] {
                assert_eq!(
                    counting.reads(term),
                    0,
                    "{}: reads of {term}",
                    query.description()
                );
            }
        }
    }

    /// Issue #1936: a graph phrase whose matcher is the walk over every
    /// posting, not two-phase, to compare scores with.
    #[derive(Debug, Clone)]
    struct OracleGraph(GraphPhraseQuery);

    /// The matches of an [`OracleGraph`], or of another reference, with
    /// their frequencies, from the one at `index` on.
    #[derive(Debug)]
    pub(crate) struct OracleMatcher {
        pub(crate) matches: Vec<(u64, u32, f32)>,
        pub(crate) index: usize,
    }

    impl Matcher for OracleMatcher {
        fn doc_id(&self) -> u64 {
            self.matches
                .get(self.index)
                .map_or(u64::MAX, |found| found.0)
        }
        fn next(&mut self) -> Result<bool> {
            if self.index < self.matches.len() {
                self.index += 1;
            }
            Ok(self.index < self.matches.len())
        }
        fn skip_to(&mut self, target: u64) -> Result<bool> {
            while self.index < self.matches.len() && self.matches[self.index].0 < target {
                self.index += 1;
            }
            Ok(self.index < self.matches.len())
        }
        fn cost(&self) -> u64 {
            self.matches.len() as u64
        }
        fn is_exhausted(&self) -> bool {
            self.index >= self.matches.len()
        }
        fn term_freq(&self) -> u64 {
            self.matches
                .get(self.index)
                .map_or(0, |found| u64::from(found.1))
        }
        fn weighted_term_freq(&self) -> f32 {
            self.matches.get(self.index).map_or(0.0, |found| found.2)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl Query for OracleGraph {
        fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
            Ok(Box::new(OracleMatcher {
                matches: reference_matches(&self.0, reader),
                index: 0,
            }))
        }
        fn scorer(
            &self,
            reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::scorer::Scorer>> {
            self.0.scorer(reader)
        }
        fn rewrite(&self, reader: &dyn LexicalIndexReader) -> Result<Option<Box<dyn Query>>> {
            Ok(self.0.rewrite(reader)?.map(|rewritten| {
                let graph = rewritten
                    .as_any()
                    .downcast_ref::<GraphPhraseQuery>()
                    .expect("a graph phrase rewrites to one")
                    .clone();
                Box::new(OracleGraph(graph)) as Box<dyn Query>
            }))
        }
        fn validate_boosts(&self) -> Result<()> {
            self.0.validate_boosts()
        }
        fn boost(&self) -> f32 {
            self.0.boost()
        }
        fn set_boost(&mut self, boost: f32) {
            self.0.set_boost(boost);
        }
        fn description(&self) -> String {
            format!("Oracle({})", self.0.description())
        }
        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }
        fn is_empty(&self, reader: &dyn LexicalIndexReader) -> Result<bool> {
            self.0.is_empty(reader)
        }
        fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
            self.0.cost(reader)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn field(&self) -> Option<&str> {
            Query::field(&self.0)
        }
        fn collect_positional_field_refs(&self, out: &mut std::collections::HashSet<String>) {
            self.0.collect_positional_field_refs(out);
        }
    }

    /// Issue #1936: random Boolean queries of terms and graph phrases (with
    /// slops and arc boosts), with `Must`, `Should`, `MustNot` and `Filter`
    /// clauses and `minimum_should_match`, searched over six segments with
    /// deleted documents, find the documents and the score bits the same
    /// queries find with the walk over every posting in place of each graph
    /// phrase's matcher. A query that runs on Block-Max WAND, which the
    /// oracle does not join, finds the same documents and scores within
    /// 1e-5, as the Block-Max WAND tests compare.
    #[test]
    fn graph_phrases_score_as_before_over_segments() {
        use crate::lexical::search::searcher::LexicalSearchRequest;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let mut rng = Lcg(19368);
        let mut queries = 0;
        for case in 0..20 {
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = LexicalIndexConfig::builder()
                .analyzer(Arc::new(whitespace_analyzer()))
                .build();
            let store = LexicalStore::new(storage, config).unwrap();
            let texts = random_texts(&mut rng, 60);
            for (id, text) in texts.iter().enumerate() {
                let doc = Document::builder().add_text("body", text.as_str()).build();
                store.upsert_document(id as u64, doc).unwrap();
                if (id + 1) % 10 == 0 {
                    store.commit().unwrap();
                }
            }
            for id in (0..60).step_by(7) {
                store.delete_document_by_internal_id(id).unwrap();
            }
            store.commit().unwrap();
            for _ in 0..6 {
                let mut graphs = Vec::new();
                let mut clauses: Vec<(u64, Option<usize>, &str)> = Vec::new();
                for _ in 0..2 + rng.below(3) {
                    let occur = rng.below(4);
                    if rng.below(2) == 0
                        && let Some(arcs) = random_graph(&mut rng)
                    {
                        graphs.push(random_graph_query(&mut rng, arcs));
                        clauses.push((occur, Some(graphs.len() - 1), ""));
                        continue;
                    }
                    let word = super::test_support::WORDS[rng.below(4) as usize];
                    clauses.push((occur, None, word));
                }
                let minimum = rng.below(2) as usize;
                let build = |oracle: bool| -> Box<dyn Query> {
                    let mut query = BooleanQuery::new();
                    for &(occur, graph, word) in &clauses {
                        let clause: Box<dyn Query> = match graph {
                            Some(index) if oracle => Box::new(OracleGraph(graphs[index].clone())),
                            Some(index) => Box::new(graphs[index].clone()),
                            None => Box::new(TermQuery::new("body", word)),
                        };
                        match occur {
                            0 => query.add_must(clause),
                            1 => query.add_should(clause),
                            2 => query.add_must_not(clause),
                            _ => query.add_filter(clause),
                        }
                    }
                    Box::new(query.with_minimum_should_match(minimum))
                };
                let hits = |query: Box<dyn Query>| {
                    let mut hits: Vec<(u64, u32)> = store
                        .search(LexicalSearchRequest::new(query).limit(1_000))
                        .unwrap()
                        .hits
                        .iter()
                        .map(|hit| (hit.doc_id, hit.score.to_bits()))
                        .collect();
                    hits.sort_unstable();
                    hits
                };
                let (got, want) = (hits(build(false)), hits(build(true)));
                // A Should-only query of graph phrases and terms runs on
                // Block-Max WAND, which adds a document's clauses in its own
                // order, and the oracle, no leaf of it, on the Boolean's
                // scorer: their sums may differ in the last bits.
                let bmw =
                    crate::lexical::index::inverted::bmw::is_bmw_eligible(build(false).as_ref())
                        .is_some();
                let agree = if bmw {
                    got.len() == want.len()
                        && got
                            .iter()
                            .zip(&want)
                            .all(|(&(got_doc, got_bits), &(doc, bits))| {
                                let (score, reference) =
                                    (f32::from_bits(got_bits), f32::from_bits(bits));
                                got_doc == doc
                                    && (score - reference).abs()
                                        < 1e-5_f32.max(1e-5 * reference.abs())
                            })
                } else {
                    got == want
                };
                assert!(
                    agree,
                    "case {case}, Block-Max WAND {bmw}: {}: {got:?} against {want:?}",
                    build(false).description()
                );
                queries += 1;
            }
        }
        assert_eq!(queries, 120);
    }
}
