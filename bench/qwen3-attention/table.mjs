// node table.mjs results/x.json — median [p10, p90] ms per call, max abs error vs the first spec.
import { readFileSync } from "node:fs";
const r = JSON.parse(readFileSync(process.argv[2], "utf8"));
if (r.rows[0]?.warm) {
  console.log("L    " + r.specs.join(" | ") + `  (reps=${r.reps ?? 1})`);
  for (const row of r.rows) {
    const cells = row.warm.map(
      (w) =>
        `${w.median.toFixed(2)} [${w.p10.toFixed(2)}, ${w.p90.toFixed(2)}]`,
    );
    console.log(
      String(row.length).padEnd(5),
      cells.join("  "),
      " err",
      row.errs.map((e) => e.toExponential(1)).join(","),
    );
  }
} else {
  console.log(
    r.spec,
    "first call per bucket (ms):",
    r.rows.map((x) => `${x.length}:${x.first.toFixed(0)}`).join(" "),
  );
}
