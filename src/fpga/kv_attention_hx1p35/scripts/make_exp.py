"""Generate the fixed-point exponential constants used by the RTL."""
from math import exp

for name, length, div in (("INTEGER_EXP", 25, 1), ("FRACTION_EXP", 65, 64)):
    coeff = [round(exp(-i / div) * 2**24) for i in range(length)]
    print(f"    localparam logic [24:0] {name}[0:{length-1}] = '{{")
    print("        " + ",\n        ".join(
        ", ".join(f"25'd{n}" for n in coeff[i:i+8]) for i in range(0, length, 8)
    ) + "\n    };")
