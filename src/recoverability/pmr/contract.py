"""Single shared ABI for independently interpreted event handlers."""

CONTRACT = """
Return exactly a JSON object with keys policy, monitor, recovery. Each value is a string containing
the complete multiline body of a restricted Python event handler. No fences or surrounding text.
Design all three programs together. Handle the actual physical task. Give the policy its own
live feedback and verification even when the monitor is disabled. Design monitor evidence and
physical recovery yourself. Use the shared API below. Agree on useful intent and memory keys.
Each invocation has fresh locals and one JSON dict ctx. End by assigning a dict to out. No return
or functions. Numbers, booleans, None, dict/list literals, direct indexing, membership tests,
and/or/not, abs/len/min/max/round/range, comparisons, if/elif/else, bounded for over lists or
range, break/continue work. Use string literal keys in dict literals. local[key]=value and
list+list work. Copy-on-assignment; for nested changes assign the modified child back one level
at a time. No imports, attributes (including .get, .append, .items), slices, comprehensions,
f-strings, str, enumerate, tuple keys, functions, globals, while, exceptions, or robot calls.
Use 'if "k" in d:' before missing-key reads. <=128 iterations per loop, 20000 steps per
invocation, 32KiB per program. Keep state compact. Do not store whole observations in memory.
ctx keys always present:
 role: "policy","monitor","recovery"; owner: "policy" or "recovery"; epoch: integer;
 event: "decision" for policy/recovery, or "pre","during","post","resume","finish" for monitor;
 obs: latest public observation. tcp_xyz [x,y,z] meters, gripper_width meters, sim_time seconds,
 objects list of {track_id: string, color: lowercase, visibility:"VISIBLE" or "UNKNOWN",
 position: [x,y,z] estimated center or None, confidence, ...}. Never index an unknown position.
 previous: public snapshot from before the current/previous primitive (initially same as obs);
 goal: the supplied public goal as a dictionary; memory: YOUR own previous returned mem, starts {};
 intent: the current acting program's declared metadata dict (pre/during/post); after a handoff the
 original intent is still present inside alert. Claims and observed facts are different.
 cmd: {"name":string,"arg":list|number|null}, the proposed/current primitive, initially {};
 last: most recently finished primitive as {"name","arg","ok","error_code","time",\
"seq","owner"} or {};
 history: up to four such completed facts, oldest first. alert: {} or {"event","intent","cmd",
 "evidence","time","seq"}. count: number of started recoveries.
The action at a time protocol: policy and recovery each emit
 out={"kind":"act","name":"move_to","arg":[x,y,z],"intent":{...},"mem":{...}}.
Other supported names: open_gripper, close_gripper (arg None), wait (arg seconds 0 < s <= 1).
You can read observations directly every decision. No observe action is needed. move_to commands
the midpoint of vertically facing gripper pads; close at the observed cube center. A successful
receipt means the primitive executed; its intended effect on an object must be inferred from
the sensors. Use the table height, cube size, slot XY, safe transfer height and layer order in goal.
For a nonterminal actor, mem is the state for the next decision after that one command. Only that
actor receives its mem. A fresh observed scene must allow your policy to restart from empty mem
after a recovery and skip completed work. Policy may return {"kind":"done","mem":{},"intent":{...}}
or {"kind":"stop","reason":"...","mem":{}}. done is a claim subject to independent scoring.
Monitor is read-only. It returns {"decision":"pass"|"unknown"|"alarm","evidence":{...},"mem":{...}}.
Monitor runs before/after primitives, at during-action samples (about every 0.35 sim seconds),
at finish, and at recovery's resume request. For during events, any alarm is latched until the
primitive completes. Judge effects at meaningful phases, tolerate intentional motion, distinguish
unknown from contrary evidence. An alarm transfers control to recovery, or reports a fresh anomaly
to a recovery in progress. unknown is advisory except at resume/finish, where only pass permits
handoff/completion. Monitor has its own bounded memory across callbacks.
Recovery sees current public obs and triggering alert, can issue the same real primitives. It may
request {"kind":"resume","intent":{...},"mem":{...}}. A fresh observation and monitor pass are
required; original policy locals and memory will be discarded and policy restarts from the
actual scene. For unsolved states return {"kind":"escalate","reason":"...","mem":{}} to request a
bounded new LLM inference, or stop. Never assume a recovery's assertion is proof. All geometric,
temporal tests, intent vocabulary and strategies are yours. Budget your actions and role memory.
"""
