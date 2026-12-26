//! An analyzed document whose terms are grouped, as the writer's posting
//! buffer takes them (Issue #2067).
//!
//! An [`AnalyzedDocument`] lists every occurrence of a term with its own
//! text. The buffer needs each term once, under the key that a term
//! dictionary knows it by, with that key's hash and its positions. All of that
//! follows from the document and the writer's configuration alone, so it is
//! worked out where the document is analyzed: without the writer's lock, and
//! for several documents at once. The occurrences are freed there too, on the
//! thread that allocated them.
//!
//! What is left for the buffer is to find the term and to append its posting.

use std::sync::LazyLock;

use ahash::AHashMap;
use hashbrown::HashTable;

use crate::lexical::core::analyzed::{AnalyzedDocument, AnalyzedTerm, TermReading};
use crate::lexical::core::field::FieldValue;
use crate::lexical::index::inverted::writer::InvertedIndexWriterConfig;

/// A document ready for the writer's buffer: an [`AnalyzedDocument`] with each
/// of its terms once. See the [module docs](self).
///
/// Only a writer's [`FieldAnalyzer`](crate::lexical::writer::FieldAnalyzer)
/// makes one, and only the writer of the inverted index reads it.
#[derive(Debug, Clone)]
pub struct InvertedDocument {
    pub(crate) terms: DocumentTerms,
    pub(crate) stored_fields: AHashMap<String, FieldValue>,
    pub(crate) field_lengths: AHashMap<String, u32>,
    pub(crate) point_values: AHashMap<String, Vec<Vec<f64>>>,
    pub(crate) highlight_tokens: AHashMap<String, Vec<u8>>,
    pub(crate) term_readings: AHashMap<String, Vec<TermReading>>,
}

impl InvertedDocument {
    /// Group the terms of `document` for a writer configured by `config`,
    /// which decides which fields store term positions. A writer with another
    /// configuration must not get the result: it takes the positions as they
    /// are here.
    pub(crate) fn new(document: AnalyzedDocument, config: &InvertedIndexWriterConfig) -> Self {
        // Destructured in full so a new `AnalyzedDocument` field cannot be
        // silently dropped here.
        let AnalyzedDocument {
            field_terms,
            stored_fields,
            field_lengths,
            point_values,
            highlight_tokens,
            term_readings,
        } = document;
        let fields = field_terms.iter().map(|(field, terms)| {
            let stores_positions = config.stores_term_positions(field);
            (field.as_str(), terms.as_slice(), stores_positions)
        });
        Self {
            terms: DocumentTerms::new(fields),
            stored_fields,
            field_lengths,
            point_values,
            highlight_tokens,
            term_readings,
        }
    }
}

/// The terms of a document, in three arrays however many there are.
#[derive(Debug, Clone)]
pub(crate) struct DocumentTerms {
    /// The terms' keys, `<field>:<term>`, one after the other.
    keys: Vec<u8>,
    terms: Vec<Term>,
    /// The terms' positions, one term after the other.
    positions: Vec<u32>,
}

#[derive(Debug, Clone)]
struct Term {
    /// [`hash_key`] of the key.
    hash: u64,
    /// Where the key ends. It starts where that of the term before ends.
    key_end: usize,
    /// Where the positions end, likewise.
    positions_end: usize,
    frequency: u32,
    has_positions: bool,
}

/// A term of a [`DocumentTerms`].
pub(crate) struct DocumentTerm<'a> {
    /// `<field>:<term>`.
    pub(crate) key: &'a [u8],
    /// [`hash_key`] of the key.
    pub(crate) hash: u64,
    pub(crate) frequency: u32,
    /// As many as the frequency, if the term's field stores them.
    pub(crate) positions: Option<&'a [u32]>,
}

impl DocumentTerms {
    /// Group the occurrences of a document's terms.
    ///
    /// Those with one key make one term, also when two fields make that key,
    /// but for those with positions and those without: a posting holds
    /// either. The term's frequency is their number. The exception is a
    /// single occurrence without a position, which has the frequency it comes
    /// with: a merge replays a whole posting as one such occurrence (Issue
    /// #1234).
    ///
    /// # Arguments
    ///
    /// * `fields` - Each field's name, the occurrences of its terms, and
    ///   whether it stores their positions.
    pub(crate) fn new<'a>(
        fields: impl Iterator<Item = (&'a str, &'a [AnalyzedTerm], bool)> + Clone,
    ) -> Self {
        let (mut occurrences, mut key_bytes) = (0, 0);
        for (field, terms, _) in fields.clone() {
            occurrences += terms.len();
            let text: usize = terms.iter().map(|term| term.term.len()).sum();
            key_bytes += text + terms.len() * (field.len() + 1);
        }
        let mut keys = Vec::with_capacity(key_bytes);
        let mut terms: Vec<Term> = Vec::with_capacity(occurrences);
        // The numbers of the terms, by the hash of their key.
        let mut table: HashTable<u32> = HashTable::with_capacity(occurrences);
        // The number of the term of each occurrence with a position, and that
        // position.
        let mut positioned = Vec::with_capacity(occurrences);

        for (field, occurrences, has_positions) in fields {
            for occurrence in occurrences {
                let start = keys.len();
                keys.extend_from_slice(field.as_bytes());
                keys.push(b':');
                keys.extend_from_slice(occurrence.term.as_bytes());
                let hash = hash_key(&keys[start..]);
                let is_term = |&number: &u32| {
                    let term = &terms[number as usize];
                    let term_start = number
                        .checked_sub(1)
                        .map_or(0, |n| terms[n as usize].key_end);
                    term.hash == hash
                        && term.has_positions == has_positions
                        && keys[term_start..term.key_end] == keys[start..]
                };
                let number = match table.find(hash, is_term) {
                    Some(&number) => {
                        keys.truncate(start);
                        number
                    }
                    None => {
                        let number = terms.len() as u32;
                        terms.push(Term {
                            hash,
                            key_end: keys.len(),
                            // How many occurrences there are, for now.
                            positions_end: 0,
                            frequency: 0,
                            has_positions,
                        });
                        table.insert_unique(hash, number, |&n| terms[n as usize].hash);
                        number
                    }
                };
                let term = &mut terms[number as usize];
                term.positions_end += 1;
                term.frequency = match (has_positions, term.positions_end) {
                    (false, 1) => occurrence.frequency,
                    (_, occurrences) => occurrences as u32,
                };
                if has_positions {
                    positioned.push((number, occurrence.position));
                }
            }
        }

        // Each term's end is where its next position goes, until it has all.
        let mut start = 0;
        for term in &mut terms {
            let count = std::mem::replace(&mut term.positions_end, start);
            if term.has_positions {
                start += count;
            }
        }
        // A document that repeats its terms leaves most of the room for the
        // occurrences free, and may wait for its turn with it.
        if terms.len() < terms.capacity() / 2 {
            keys.shrink_to_fit();
            terms.shrink_to_fit();
        }
        let mut positions = vec![0; positioned.len()];
        for (number, position) in positioned {
            let end = &mut terms[number as usize].positions_end;
            positions[*end] = position;
            *end += 1;
        }
        Self {
            keys,
            terms,
            positions,
        }
    }

    /// The terms, in the order in which each came first.
    pub(crate) fn iter(&self) -> impl Iterator<Item = DocumentTerm<'_>> {
        let (mut key_start, mut positions_start) = (0, 0);
        self.terms.iter().map(move |term| {
            let key = &self.keys[key_start..term.key_end];
            let positions = &self.positions[positions_start..term.positions_end];
            (key_start, positions_start) = (term.key_end, term.positions_end);
            DocumentTerm {
                key,
                hash: term.hash,
                frequency: term.frequency,
                positions: term.has_positions.then_some(positions),
            }
        })
    }
}

/// The hash of a term's key. One seed serves the whole process, so that the
/// posting buffers take the hashes that were worked out with the documents'
/// terms.
pub(crate) fn hash_key(key: &[u8]) -> u64 {
    static SEED: LazyLock<ahash::RandomState> = LazyLock::new(ahash::RandomState::new);
    SEED.hash_one(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An occurrence of a term, at a position and with a frequency of its own.
    fn at(term: &str, position: u32, frequency: u32) -> AnalyzedTerm {
        AnalyzedTerm::new(term.to_string(), position, frequency, (0, 0))
    }

    /// The key, frequency and positions of each term.
    fn grouped(fields: &[(&str, &[AnalyzedTerm], bool)]) -> Vec<(String, u32, Option<Vec<u32>>)> {
        let terms = DocumentTerms::new(fields.iter().copied());
        terms
            .iter()
            .map(|term| {
                assert_eq!(term.hash, hash_key(term.key));
                let key = String::from_utf8(term.key.to_vec()).unwrap();
                (key, term.frequency, term.positions.map(<[u32]>::to_vec))
            })
            .collect()
    }

    fn term(
        key: &str,
        frequency: u32,
        positions: Option<&[u32]>,
    ) -> (String, u32, Option<Vec<u32>>) {
        (key.to_string(), frequency, positions.map(<[u32]>::to_vec))
    }

    /// The analyzer counts the occurrences of a term as they come, so each
    /// carries another frequency: their number is what counts. The positions
    /// stay in order, however the terms alternate.
    #[test]
    fn each_term_comes_once_with_all_its_positions() {
        let body = [
            at("a", 0, 1),
            at("b", 1, 1),
            at("a", 2, 2),
            at("c", 2, 1),
            at("b", 9, 2),
            at("a", 11, 3),
        ];
        assert_eq!(
            grouped(&[("body", &body, true), ("title", &body[..2], true)]),
            [
                term("body:a", 3, Some(&[0, 2, 11])),
                term("body:b", 2, Some(&[1, 9])),
                term("body:c", 1, Some(&[2])),
                term("title:a", 1, Some(&[0])),
                term("title:b", 1, Some(&[1])),
            ]
        );
        assert!(grouped(&[]).is_empty());
        assert!(grouped(&[("body", &[], true)]).is_empty());
    }

    /// A document waits for its turn with little more than its terms take, also
    /// when it repeats few of them many times.
    #[test]
    fn repeated_terms_leave_no_room_behind() {
        let body: Vec<_> = (0..10_000)
            .map(|position| at(["a", "b", "c"][position as usize % 3], position, 1))
            .collect();
        let terms = DocumentTerms::new([("body", &body[..], true)].into_iter());
        assert_eq!((terms.terms.len(), terms.keys.len()), (3, 18));
        assert!(terms.terms.capacity() < 100 && terms.keys.capacity() < 1_000);
        assert_eq!(terms.positions.capacity(), 10_000);
    }

    /// Without positions, only the occurrence that stands for a whole posting
    /// has a frequency to give.
    #[test]
    fn a_single_occurrence_without_a_position_has_its_own_frequency() {
        let tags = [at("x", 0, 7), at("y", 0, 5), at("y", 1, 5), at("z", 2, 1)];
        assert_eq!(
            grouped(&[("tags", &tags, false)]),
            [
                term("tags:x", 7, None),
                term("tags:y", 2, None),
                term("tags:z", 1, None),
            ]
        );
        assert_eq!(
            grouped(&[("tags", &tags[..1], true)]),
            [term("tags:x", 1, Some(&[0]))]
        );
    }

    /// Two fields that make one key make one term, unless only one of them
    /// stores positions.
    #[test]
    fn a_key_of_two_fields_is_one_term_with_positions_and_one_without() {
        let (first, second) = ([at("b:c", 4, 1)], [at("c", 6, 1)]);
        assert_eq!(
            grouped(&[("a", &first, true), ("a:b", &second, true)]),
            [term("a:b:c", 2, Some(&[4, 6]))]
        );
        assert_eq!(
            grouped(&[("a", &first, true), ("a:b", &second, false)]),
            [term("a:b:c", 1, Some(&[4])), term("a:b:c", 1, None)]
        );
    }
}
