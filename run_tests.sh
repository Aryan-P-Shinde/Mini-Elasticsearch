#!/usr/bin/env bash
# Runs every test file and prints a summary. Takes about 1-2 minutes.
#   bash run_tests.sh            # all
#   bash run_tests.sh wand hll   # just these (names without test_ / .py)
set -u
cd "$(dirname "$0")"
names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  names=(basic segments hnsw hybrid analyzer storage wand hll analytics percentiles api gcpause cluster replication failure_detect raft ha ha_real fst)
fi
fail=0
for n in "${names[@]}"; do
  out=$(python3 "tests/test_${n}.py" 2>&1); code=$?
  passed=$(echo "$out" | grep -c '^ok ')
  if [ $code -eq 0 ]; then echo "PASS  test_${n}  (${passed} tests)"; else echo "FAIL  test_${n}"; echo "$out" | tail -15; fail=1; fi
done
[ $fail -eq 0 ] && echo "ALL TESTS PASSED" || { echo "SOME TESTS FAILED"; exit 1; }
