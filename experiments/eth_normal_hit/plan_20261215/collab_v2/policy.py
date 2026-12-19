"""Pure decisions. Phase A does not execute any returned actions."""
MAX_CONSULT = 3


def dialogue(phase, n, event, *, valid, dual=False, both=False,
             started=False, paused=False):
    stop = ("HALTED", n, "NOTIFY_USER")
    if not valid or type(n) is not int or not 0 <= n <= MAX_CONSULT:
        return stop
    if (paused and not started) or (started and phase != "RUNNING" and not paused):
        return stop
    checking = phase in {"CHECK", "RECHECK"}
    if event in {"NEEDS_CONSULT", "CHALLENGE"} and (
            checking or phase in {"ALIGNED", "RUNNING", "QUESTION_PENDING"}):
        if n == MAX_CONSULT or (phase == "RUNNING" and not (started and paused)):
            return stop
        return "CONSULTING", n + 1, "RESERVE_CONSULT"
    if phase == "CONSULTING" and event in {"CONFIRM", "CLARIFY"}:
        return "RECHECK", n, "RESERVE_REPLY"
    if phase == "CONSULTING" and event == "REPLAN":
        return "FROZEN", n, "REPLY_HOLD_AND_NOTIFY"
    if checking and event == "DISAGREE" and n < MAX_CONSULT:
        return "QUESTION_PENDING", n, "WAIT_FOR_QUESTION"
    if checking and event == "AGREE" and dual and both:
        return "ALIGNED", n, "RECORD_ALIGNMENT"
    if phase == "ALIGNED" and event == "GO" and dual and both:
        if started and paused:
            return "RUNNING", n, "CONTINUE_SAME_RUN"
        if not started and not paused:
            return "RUNNING", n, "START_ONCE"
    if phase == "RUNNING" and event == "DONE" and started and not paused:
        return "RECEIVED", n, "CHECK_RECEIPT"
    return stop


def transition(receipt, s):
    if s.unsafe or s.phase != "RECEIVED" or receipt["job_id"] != s.job or receipt["status"] != "DONE":
        return "HALT"
    rc = receipt["exit_code"]
    if type(rc) is not int or rc != 0:
        return "HALT"
    if s.review == "NEW":
        return "RESERVE_REVIEW" if s.reviews_left > 0 else "LIMIT"
    if s.review == "RUNNING":
        return "WAIT"
    if s.review != "PASS":
        return "HALT"
    if not s.archive_ready or not s.artifacts_ready:
        return "WAIT"
    if s.next_id is None or s.jobs_left <= 0 or s.reviews_left <= 0:
        return "FINISH"
    if s.next_id not in s.allowed_next or not s.queue_empty:
        return "HALT"
    return "RESERVE_PUBLISH"


def answer_schema(decision):
    fields = {k: v for k, v in decision["properties"].items()
              if k not in {"receipt_sha256", "verdict", "next_id"}}
    fields.update({k: {"type": "string"} for k in
                   ("epoch", "task_sha256", "proposal_sha256", "question_sha256", "response")})
    fields["round"] = {"type": "integer", "enum": [1, 2, 3]}
    fields["resolution"] = {"type": "string",
                            "enum": ["CONFIRM", "CLARIFY", "REPLAN", "ESCALATE"]}
    return {"type": "object", "additionalProperties": False,
            "properties": fields, "required": list(fields)}
