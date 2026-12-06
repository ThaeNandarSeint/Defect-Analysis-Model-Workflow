/** Categorical slots (dark mode) from the dataviz reference palette, assigned in fixed order by class index - never
 * cycled per chart, so a class keeps its colour on every chart. More than 8 classes: the rest share a neutral grey. */
export const CATEGORICAL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
export const OVERFLOW = "#8c8c8c";
export const classColor = (index: number) => CATEGORICAL[index] ?? OVERFLOW;
