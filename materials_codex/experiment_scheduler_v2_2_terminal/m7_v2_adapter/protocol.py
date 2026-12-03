"""Frozen M7 decision and time limits."""

TOOL_LIMIT, TOKEN_LIMIT, WALL_SECONDS = 150, 8_000_000, 7200
TOOL_WALL_SECONDS = 3600
# Each successful planning iteration either proposes one scientific tool or finish.
# The extra iteration permits the explicit denial of a proposed 151st tool.
ITERATION_BOUND = TOOL_LIMIT + 1
SPE_BATCH_SIZE, GENERATION_BATCH_SIZE = 8, 16
