"""Test data shared by several test files."""
from ragzoo.schema import Session, Turn


def corpus():
    s1 = Session("S1", "1 May 2023", [Turn(f"D1:{i}", "Ann" if i % 2 else "Bob", f"filler talk number {i} about weather", "S1") for i in range(1, 40)])
    s1.turns[10].text = "The launch date is March 3 for the zebra project"
    s2 = Session("S2", "9 May 2023", [Turn(f"D2:{i}", "Ann", f"more chatter {i}", "S2") for i in range(1, 20)])
    return [s1, s2]
