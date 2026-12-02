# usage: source claim.sh <kind>; whichever device class starts first owns the final run, the other exits 1
mkdir -p results/question_type_v2/final
if mkdir results/question_type_v2/final/CLAIM 2>/dev/null; then echo "$1" > results/question_type_v2/final/CLAIM/kind; fi
sleep 3
[ "$(cat results/question_type_v2/final/CLAIM/kind)" = "$1" ] || { echo "final run already owned by $(cat results/question_type_v2/final/CLAIM/kind); exiting"; exit 1; }
