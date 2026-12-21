# 6. Checking and recovering

Check every key step before the next one. Read the Move and Grip lines and check the
current pictures with `robot.look()`. A picture taken before a motion is stale afterwards.
The conversation keeps the start pictures and the most recent others.

If the outcome is uncertain, stop and report the observed state. Do not attempt a blind
recovery or assume the operator wants the robot returned home. A read-only inspection
ends after reporting what you can see.

Physical success is judged by the operator. Report the observations, any failed calls and
what remains incomplete with `finish`. Use status `done` when the requested work is complete.
Make exactly one native tool call per reply, `python` or `finish` when ending the session.
