"""rnn_cell_tm's [tables]: each table walked once, in tile order; within a
tile the gate rows are read in the schedule's order (GRU r nx z nh, Dreamer
reset update cand: one row back), and the act scratch rows are rewritten
every tile (LSTM rows 0..4, the GRUs rows 0..2)."""


def tables(plan):
    p = plan.params
    if p["lstm"]:
        return {"gates": {}, "c": {}, "h_out": {}, "c_out": {}, "act": {"jump_back": 4}, "ones": {}}
    gates = "gates3" if p["dreamer"] else "gates"
    return {gates: {"jump_back": 1}, "h": {}, "h_out": {}, "act": {"jump_back": 2}, "ones": {}}
