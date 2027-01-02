use concurrent_map::ConcurrentMap;
use std::collections::BTreeMap;
use std::ops::Bound;

fn assert_ranges_match_btreemap<const FANOUT: usize>(keys: &[u64]) {
    let map = ConcurrentMap::<u64, u64, FANOUT>::default();
    let mut model = BTreeMap::new();
    for &k in keys {
        map.insert(k, k ^ 0xa5a5);
        model.insert(k, k ^ 0xa5a5);
    }

    let expected_fwd: Vec<_> = model.iter().map(|(&k, &v)| (k, v)).collect();
    let expected_rev: Vec<_> = model.iter().rev().map(|(&k, &v)| (k, v)).collect();
    assert_eq!(map.iter().collect::<Vec<_>>(), expected_fwd);
    assert_eq!(map.iter().rev().collect::<Vec<_>>(), expected_rev);
    assert_eq!(map.range(..).collect::<Vec<_>>(), expected_fwd);
    assert_eq!(map.range(..).rev().collect::<Vec<_>>(), expected_rev);

    let bounds: [(Bound<u64>, Bound<u64>); 10] = [
        (Bound::Unbounded, Bound::Included(0)),
        (Bound::Unbounded, Bound::Included(250)),
        (Bound::Unbounded, Bound::Excluded(250)),
        (Bound::Included(50), Bound::Unbounded),
        (Bound::Excluded(50), Bound::Unbounded),
        (Bound::Included(50), Bound::Included(250)),
        (Bound::Included(50), Bound::Excluded(250)),
        (Bound::Excluded(50), Bound::Included(250)),
        (Bound::Excluded(50), Bound::Excluded(250)),
        (Bound::Included(0), Bound::Included(600)),
    ];

    for bound in bounds {
        let exp_fwd: Vec<_> = model.range(bound).map(|(&k, &v)| (k, v)).collect();
        let exp_rev: Vec<_> = model.range(bound).rev().map(|(&k, &v)| (k, v)).collect();
        assert_eq!(map.range(bound).collect::<Vec<_>>(), exp_fwd);
        assert_eq!(map.range(bound).rev().collect::<Vec<_>>(), exp_rev);
    }
}

#[test]
fn rev_and_fwd_ranges_match_btreemap_across_fanouts() {
    let mut keys = Vec::new();
    let mut x = 0x1234_5678_9abc_def0_u64;
    for i in 0..400_u64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        keys.push((x % 600) * 2 + (i & 1));
    }

    assert_ranges_match_btreemap::<4>(&keys);
    assert_ranges_match_btreemap::<5>(&keys);
    assert_ranges_match_btreemap::<8>(&keys);
    assert_ranges_match_btreemap::<64>(&keys);
}

#[test]
fn rev_iter_sees_all_preexisting_keys_after_left_sibling_splits() {
    // Use FANOUT=8 so the root index holds multiple sibling leaves at once.
    // Clone the map so Arc::strong_count > 1 and writes use lock-free RCU splits.
    let map = ConcurrentMap::<u64, u64, 8>::default();
    let writer = map.clone();

    let preexisting: Vec<u64> = (1..=30).map(|i| i * 10).collect();
    for &k in &preexisting {
        writer.insert(k, k);
    }

    let mut iter = map.iter();
    let mut seen = Vec::new();

    // Pop one item from the back so current_back and back_parent are active.
    if let Some((k, v)) = iter.next_back() {
        assert_eq!(k, v);
        seen.push(k);
    }

    // Force splits in every earlier leaf while `iter` holds its cached `back_parent`.
    for base in 1..30_u64 {
        for off in 1..=7_u64 {
            let k = base * 10 + off;
            writer.insert(k, k);
        }
    }

    for (k, v) in iter.rev() {
        assert_eq!(k, v);
        if let Some(&prev) = seen.last() {
            assert!(k < prev, "non-descending reverse order: {k} >= {prev}");
        }
        seen.push(k);
    }

    // Every pre-existing key must be observed despite splits in cached left siblings.
    for &k in &preexisting {
        assert!(
            seen.contains(&k),
            "missed pre-existing key {k} after left-sibling splits"
        );
    }
}

#[test]
fn rev_iter_handles_concurrent_merges_and_empty_leaves() {
    let map = ConcurrentMap::<u64, u64, 8>::default();
    let writer = map.clone();

    for k in 0..40_u64 {
        writer.insert(k * 10, k * 10);
    }

    // With FANOUT=8 sequential inserts, leaves hold 6 keys each:
    // [0..50], [60..110], [120..170], [180..230], [240..290], ...
    // Bound at ..240 so current_back is interior leaf [180..230] (hi = Some(240)).
    let mut iter = map.range(..240);
    let mut seen = Vec::new();
    let first = iter.next_back().unwrap();
    assert_eq!(first, (230, 230));
    seen.push(first.0);

    // Shrink leaf [180..230] down to MERGE_SIZE (1 key: 230, already yielded)
    // and empty [60..110] so both merge-deduplication and empty-leaf skipping run.
    for k in [180_u64, 190, 200, 210, 220, 60, 70, 80, 90, 100, 110] {
        writer.remove(&k);
    }
    // Trigger cooperative merge: leaf [120..170] absorbs [230], raising its hi to 240.
    assert_eq!(writer.get(&230), Some(230));

    for (k, v) in iter.rev() {
        assert_eq!(k, v);
        let prev = *seen.last().unwrap();
        assert!(k < prev, "duplicate or out-of-order key {k} >= {prev}");
        seen.push(k);
    }

    for k in [0_u64, 10, 20, 30, 40, 50, 120, 130, 140, 150, 160, 170] {
        assert!(seen.contains(&k), "missed surviving key {k} after merges");
    }
}

#[test]
fn get_lte_slow_path_across_empty_leaves() {
    let map = ConcurrentMap::<u64, u64, 4>::default();
    let writer = map.clone();

    for k in 0..40_u64 {
        writer.insert(k * 10, k * 10);
    }
    // Remove keys in the middle so get_lte hits leaves with no key <= query.
    for k in 10..30_u64 {
        writer.remove(&(k * 10));
    }

    assert_eq!(map.get_lte(&255), Some((90, 90)));
    assert_eq!(map.get_lte(&90), Some((90, 90)));
    assert_eq!(map.get_lte(&5), Some((0, 0)));
}

#[test]
fn concurrent_rev_scan_under_splits_and_merges() {
    let map = ConcurrentMap::<u64, u64, 4>::default();
    let sentinels: Vec<u64> = (0..128_u64).map(|i| i * 8).collect();
    for &k in &sentinels {
        map.insert(k, k);
    }

    std::thread::scope(|s| {
        let writer_map = map.clone();
        let writer = s.spawn(move || {
            for round in 0..20_u64 {
                for i in 0..128_u64 {
                    let k = i * 8 + 1 + (round % 5);
                    writer_map.insert(k, k);
                }
                for i in 0..128_u64 {
                    let k = i * 8 + 1 + (round % 5);
                    writer_map.remove(&k);
                }
            }
        });

        let mut readers = Vec::new();
        for _ in 0..4 {
            let reader_map = map.clone();
            let sentinels_ref = &sentinels;
            readers.push(s.spawn(move || {
                for _ in 0..30 {
                    let mut prev = u64::MAX;
                    let mut seen_sentinels = 0_usize;
                    for (k, v) in reader_map.iter().rev() {
                        assert_eq!(k, v);
                        assert!(k < prev, "reverse scan out of order: {k} >= {prev}");
                        prev = k;
                        if k % 8 == 0 && k < 128 * 8 {
                            seen_sentinels += 1;
                        }
                    }
                    assert_eq!(
                        seen_sentinels,
                        sentinels_ref.len(),
                        "missed sentinel during concurrent reverse scan"
                    );
                }
            }));
        }

        writer.join().unwrap();
        for r in readers {
            r.join().unwrap();
        }
    });
}
