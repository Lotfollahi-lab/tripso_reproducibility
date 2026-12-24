#!/bin/bash
# Moves runs_gene_emb/{run}/output_{base,global}/ into runs_gene_emb/{run}/seed_0/, skipping
# runs with a live LSF job or recent writes (idempotent).
#
# Usage: bash job_scripts/migrate_runs_to_seed_layout.sh [RUN ...]
#   e.g. bash job_scripts/migrate_runs_to_seed_layout.sh                 # all runs found
#        DRY_RUN=1 bash job_scripts/migrate_runs_to_seed_layout.sh       # look first
#        FORCE=1 bash job_scripts/migrate_runs_to_seed_layout.sh state_learned_h2048

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUNS_DIR="${ROOT_DIR}/runs_gene_emb"
SEED_DIR="seed_0"

DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"

if [[ $# -gt 0 ]]; then
    RUNS=("$@")
else
    RUNS=()
    for d in "${RUNS_DIR}"/*/; do
        [[ -d "${d}" ]] && RUNS+=("$(basename "${d}")")
    done
fi

# Job rows for the two queues these runs use, collected once. `bjobs` exits non-zero with
# "No unfinished job found" when a queue is simply empty — that is a success for us. A queue
# that cannot be queried at all is NOT: some farm22 login nodes answer "No such queue" for
# the tiger22-forwarded GPU queues, and treating that as "nothing running" is exactly the
# mistake that would move a directory out from under a live job. Both queues must answer.
BJOBS_OK=1
LIVE_JOBS=""
for q in training-parallel inference; do
    if ! out="$(bjobs -a -w -q "${q}" 2>&1)" \
       && ! grep -qiE 'no (unfinished )?job found' <<<"${out}"; then
        echo "note: could not query queue '${q}': ${out}" >&2
        BJOBS_OK=0
        continue
    fi
    LIVE_JOBS+="${out}"$'\n'
done

# Second, independent guard: a run whose output_base was written to recently is assumed
# live even if bjobs says otherwise (a job name may have been changed by hand, and the
# training job writes checkpoints/logs continuously). Minutes; 0 disables.
MIN_IDLE_MIN="${MIN_IDLE_MIN:-60}"

recently_written() {
    local dir="$1"
    [[ "${MIN_IDLE_MIN}" == 0 ]] && return 1
    [[ -n "$(find "${dir}" -newermt "-${MIN_IDLE_MIN} minutes" -print -quit 2>/dev/null)" ]]
}

# bjobs -w columns: JOBID USER STAT QUEUE FROM_HOST EXEC_HOST JOB_NAME SUBMIT_TIME
# (PEND rows put "-" in EXEC_HOST, so JOB_NAME is field 7 either way). Only unfinished
# jobs matter; EXIT/DONE rows are historical and must not block a migration. Header lines
# repeat because the queues are queried separately.
live_for() {
    local run="$1"
    awk -v tag="tahoe_${run}" '
        $1 == "JOBID" || NF < 7 { next }
        {
            stat = $3; name = $7
            # tahoe_{run} / tahoe_{run}_emb are the pre-seed names; the seed-aware
            # submit_freeze_grid.sh uses tahoe_{run}_s{SEED}[_emb].
            hit = (name == tag || name == tag "_emb" || name ~ "^" tag "_s[0-9]+(_emb)?$")
            if (hit && stat != "DONE" && stat != "EXIT")
                print $1 " (" stat ", " name ")"
        }' <<<"${LIVE_JOBS}"
}

echo "runs=${RUNS[*]}  dry_run=${DRY_RUN}  force=${FORCE}"

if [[ "${BJOBS_OK}" == 0 && "${FORCE}" != 1 ]]; then
    echo "ERROR: bjobs is not reachable, so live jobs cannot be ruled out. Check by hand" >&2
    echo "       (bjobs -a -w -q training-parallel; bjobs -a -w -q inference) and re-run" >&2
    echo "       with FORCE=1 if nothing is writing into runs_gene_emb/." >&2
    exit 1
fi

MOVED=0; SKIPPED=0
for RUN in "${RUNS[@]}"; do
    RUN_DIR="${RUNS_DIR}/${RUN}"

    if [[ ! -d "${RUN_DIR}" ]]; then
        echo "${RUN}: no such run directory — skipping"; SKIPPED=$((SKIPPED + 1)); continue
    fi

    # Nothing at the old level => already migrated (or never had output dirs).
    OLD=()
    for stage in base global; do
        [[ -d "${RUN_DIR}/output_${stage}" ]] && OLD+=("output_${stage}")
    done
    if [[ ${#OLD[@]} -eq 0 ]]; then
        if [[ -d "${RUN_DIR}/${SEED_DIR}" ]]; then
            echo "${RUN}: already migrated (${SEED_DIR}/ present) — nothing to do"
        else
            echo "${RUN}: no output_* directories — nothing to do"
        fi
        continue
    fi

    if [[ "${FORCE}" != 1 ]]; then
        LIVE="$(live_for "${RUN}")"
        if [[ -n "${LIVE}" ]]; then
            echo "${RUN}: SKIPPED — live job(s) writing here:"
            sed 's/^/    /' <<<"${LIVE}"
            echo "    Re-run this script once they finish; it will pick up where it left off."
            SKIPPED=$((SKIPPED + 1))
            continue
        fi
        for stage_dir in "${OLD[@]}"; do
            if recently_written "${RUN_DIR}/${stage_dir}"; then
                echo "${RUN}: SKIPPED — ${stage_dir} was written to in the last" \
                     "${MIN_IDLE_MIN} min, so something is probably still running."
                echo "    Re-run once it is idle, or MIN_IDLE_MIN=0 / FORCE=1 to override."
                SKIPPED=$((SKIPPED + 1))
                continue 2
            fi
        done
    fi

    for stage_dir in "${OLD[@]}"; do
        SRC="${RUN_DIR}/${stage_dir}"
        DST="${RUN_DIR}/${SEED_DIR}/${stage_dir}"
        if [[ -e "${DST}" ]]; then
            echo "${RUN}: ${SEED_DIR}/${stage_dir} already exists — leaving ${stage_dir} in place" >&2
            SKIPPED=$((SKIPPED + 1))
            continue
        fi
        if [[ "${DRY_RUN}" == 1 ]]; then
            echo "  [dry-run] mkdir -p ${RUN_DIR}/${SEED_DIR} && mv ${SRC} ${DST}"
        else
            mkdir -p "${RUN_DIR}/${SEED_DIR}" && mv "${SRC}" "${DST}" || {
                echo "${RUN}: mv failed for ${stage_dir}" >&2; exit 1; }
            echo "${RUN}: ${stage_dir} → ${SEED_DIR}/${stage_dir}"
        fi
        MOVED=$((MOVED + 1))
    done
done

echo "moved=${MOVED}  skipped=${SKIPPED}"
