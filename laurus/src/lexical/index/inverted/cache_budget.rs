//! How the budget of a query reader's term caches is split among them (Issue
//! [#2105](https://github.com/mosuka/laurus/issues/2105)).
//!
//! `max_cache_memory` bounds all of them together: the cache of term
//! statistics, one for the reader, and the posting caches, one for each
//! segment. A single posting cache for all the segments would need no split,
//! but its lock would be taken for every term of every segment by every
//! thread, which made searches 7 to 20 times slower.

/// The part of the budget that the term statistics get: one in this many
/// bytes. Between 1/32 and 1/4, a search of 8.8 million documents took the
/// same time.
const TERM_INFO_PART: usize = 8;

/// The budget of a query reader's term caches, by kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CacheBudget {
    /// The bytes for the cache of term statistics.
    pub(crate) term_info: usize,
    /// The bytes for the posting caches of all the segments together.
    pub(crate) postings: usize,
}

impl CacheBudget {
    /// Split `max_bytes` between the two kinds.
    ///
    /// # Arguments
    ///
    /// * `max_bytes` - The budget. With `0`, neither kind gets anything.
    /// * `cache_postings` - Whether the segments have posting caches. The term
    ///   statistics get the whole budget otherwise.
    pub(crate) fn new(max_bytes: usize, cache_postings: bool) -> Self {
        let term_info = if cache_postings {
            max_bytes / TERM_INFO_PART
        } else {
            max_bytes
        };
        CacheBudget {
            term_info,
            postings: max_bytes - term_info,
        }
    }

    /// The bytes for the posting cache of each segment, which add up to no
    /// more than [`Self::postings`].
    ///
    /// Half is split evenly, and half by the documents. A cached list that is
    /// read in place takes the same however many documents it has, so by the
    /// documents alone a small segment could keep next to nothing. A large
    /// segment has more terms, though, and where it is not memory-mapped its
    /// lists take more (Issue #2116).
    ///
    /// # Arguments
    ///
    /// * `doc_counts` - The documents of each segment.
    pub(crate) fn posting_parts(&self, doc_counts: &[u64]) -> Vec<usize> {
        let half = self.postings / 2;
        let evenly = half / doc_counts.len().max(1);
        let all: u128 = doc_counts.iter().map(|&docs| u128::from(docs)).sum();
        doc_counts
            .iter()
            .map(|&docs| {
                // At most `half`, so it fits. Without any documents, this half
                // is split evenly too.
                let by_docs = (half as u128 * u128::from(docs))
                    .checked_div(all)
                    .map_or(evenly, |bytes| bytes as usize);
                evenly + by_docs
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_term_statistics_get_an_eighth() {
        let budget = CacheBudget::new(800, true);
        assert_eq!((budget.term_info, budget.postings), (100, 700));
    }

    #[test]
    fn without_posting_caches_the_term_statistics_get_all() {
        let budget = CacheBudget::new(800, false);
        assert_eq!((budget.term_info, budget.postings), (800, 0));
        assert_eq!(budget.posting_parts(&[5, 5]), [0, 0]);
    }

    /// A budget that is not 0 leaves some for the posting lists, whose caches
    /// are off without any; a budget of 0 leaves none to either kind.
    #[test]
    fn only_a_budget_of_zero_leaves_no_bytes_for_postings() {
        for max_bytes in 1..20 {
            assert!(
                CacheBudget::new(max_bytes, true).postings > 0,
                "{max_bytes}"
            );
        }
        let none = CacheBudget::new(0, true);
        assert_eq!((none.term_info, none.postings), (0, 0));
    }

    #[test]
    fn half_is_split_evenly_and_half_by_the_documents() {
        let budget = CacheBudget {
            term_info: 0,
            postings: 8_000,
        };
        assert_eq!(budget.posting_parts(&[7]), [8_000]);
        assert_eq!(budget.posting_parts(&[10, 10]), [4_000, 4_000]);
        assert_eq!(budget.posting_parts(&[30, 10]), [5_000, 3_000]);
        assert_eq!(budget.posting_parts(&[100, 0]), [6_000, 2_000]);
        assert_eq!(budget.posting_parts(&[0, 0]), [4_000, 4_000]);
        assert!(budget.posting_parts(&[]).is_empty());
    }

    /// The parts never add up to more than the budget, and all but what the
    /// divisions round off is given away.
    #[test]
    fn the_parts_stay_within_the_budget() {
        let uneven: Vec<u64> = (0..100).map(|i| (i * i * 37) % 1_009).collect();
        let segments: [&[u64]; 7] = [
            &[1],
            &[0],
            &[1, u64::MAX],
            &[u64::MAX, u64::MAX, u64::MAX],
            &[0; 100],
            &[10_000; 100],
            &uneven,
        ];
        for max_bytes in [0, 1, 7, 8, 9, 100, 4_096, 512 << 20, usize::MAX] {
            for cache_postings in [true, false] {
                let budget = CacheBudget::new(max_bytes, cache_postings);
                assert_eq!(
                    budget.term_info.checked_add(budget.postings),
                    Some(max_bytes)
                );
                for doc_counts in segments {
                    let at = format!("{max_bytes} bytes, {} segments", doc_counts.len());
                    let parts = budget.posting_parts(doc_counts);
                    assert_eq!(parts.len(), doc_counts.len(), "{at}");
                    let sum: u128 = parts.iter().map(|&bytes| bytes as u128).sum();
                    assert!(sum <= budget.postings as u128, "{at}: {sum}");
                    let rounded_off = budget.postings as u128 - sum;
                    assert!(
                        rounded_off <= 1 + 2 * doc_counts.len() as u128,
                        "{at}: {rounded_off} bytes are left"
                    );
                }
            }
        }
    }
}
