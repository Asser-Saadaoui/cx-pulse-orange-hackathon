"use client";

import type { FilterField, FilterLabels, FilterNode, FilterOption, FilterQuery, FilterRule } from "@/components/reui/filters/filters-types";

/** How a filter field reads its value from a row (defaults to row[field.id]). */
export type Accessors<T> = Record<string, (row: T) => unknown>;

export type TableFilters<T> = { fields: FilterField[]; accessors?: Accessors<T> };

/** French labels for the ReUI filter bar. */
export const FR_FILTER_LABELS: Partial<FilterLabels> = {
  addFilter: "Filtrer",
  advancedFilter: "Filtre avancé",
  showRecords: "Afficher les lignes",
  builderEmpty: "Aucun filtre",
  builderEmptyHint: "Ajoutez un filtre pour réduire la liste.",
  addCondition: "Ajouter un filtre",
  addConditionGroup: "Ajouter un groupe",
  clearAll: "Tout effacer",
  searchFields: "Chercher une colonne…",
  searchOperators: "Chercher une condition…",
  searchOptions: "Chercher…",
  back: "Retour",
  clear: "Effacer",
  apply: "Appliquer",
  discard: "Annuler les changements",
  empty: "Aucun résultat",
  loading: "Chargement…",
  where: "Où",
  and: "Et",
  or: "Ou",
  duplicate: "Dupliquer",
  negate: "Inverser",
  remove: "Retirer",
  chipMenu: (fieldLabel) => `Options du filtre ${fieldLabel}`,
  filtersLabel: "Filtres",
  valuePlaceholder: "saisir…",
  selectPlaceholder: "Choisir…",
  noValue: "sans valeur",
  selectCondition: "Choisir une condition",
  incomplete: "filtre incomplet",
  itemCount: (count) => `${count} éléments`,
  fieldsLabel: "Colonnes",
  resultsAnnouncement: (count) => (count === 1 ? "1 résultat" : `${count} résultats`),
  actionsLabel: "Actions",
  countAnnouncement: (count) => (count === 1 ? "1 filtre appliqué" : `${count} filtres appliqués`),
  valueCount: (count) => `${count} sélectionnés`,
  valueRange: (from, to) => `${from} à ${to}`,
  rangeFrom: (fieldLabel) => `${fieldLabel} de`,
  rangeTo: (fieldLabel) => `${fieldLabel} à`,
  rangeSeparator: "à",
  negated: (operatorLabel) => `pas ${operatorLabel}`,
  issueOperator: "Choisissez une condition",
  issueValue: "Saisissez une valeur",
  issueRange: "Saisissez les deux bornes",
  issueRangeOrder: "La fin de l'intervalle précède son début",
};

export const FR_OPERATOR_LABELS = {
  contains: "contient",
  not_contains: "ne contient pas",
  starts_with: "commence par",
  ends_with: "finit par",
  is: "est",
  is_not: "n'est pas",
  is_any_of: "est l'un de",
  is_none_of: "n'est aucun de",
  has_any_of: "contient l'un de",
  has_all_of: "contient tous",
  has_none_of: "ne contient aucun de",
  eq: "égal à",
  neq: "différent de",
  gt: "supérieur à",
  gte: "au moins",
  lt: "inférieur à",
  lte: "au plus",
  between: "entre",
  not_between: "pas entre",
  is_before: "avant",
  is_after: "après",
  is_on_or_before: "au plus tard",
  is_on_or_after: "au plus tôt",
  empty: "est vide",
  not_empty: "n'est pas vide",
};

/** Checklist options built from the data, with a count per value. */
export function facet<T>(rows: T[], get: (row: T) => unknown, label?: (v: string) => string): FilterOption[] {
  const counts = new Map<string, number>();
  for (const r of rows) {
    const v = get(r);
    if (v === null || v === undefined || v === "") continue;
    counts.set(String(v), (counts.get(String(v)) ?? 0) + 1);
  }
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([value, count]) => ({ value, label: label ? label(value) : value, count }));
}

function read<T>(row: T, id: string, accessors?: Accessors<T>) {
  const fn = accessors?.[id];
  return fn ? fn(row) : (row as Record<string, unknown>)[id];
}

function matchesRule<T>(row: T, rule: FilterRule, accessors?: Accessors<T>): boolean {
  const actual = read(row, rule.path[0], accessors);
  const value = rule.value as unknown;
  const missing = actual === null || actual === undefined || actual === "";
  const text = String(actual ?? "").toLowerCase();
  const n = Number(actual);
  const result = (() => {
    switch (rule.operator) {
      case "contains":
        return text.includes(String(value ?? "").toLowerCase());
      case "not_contains":
        return !text.includes(String(value ?? "").toLowerCase());
      case "starts_with":
        return text.startsWith(String(value ?? "").toLowerCase());
      case "ends_with":
        return text.endsWith(String(value ?? "").toLowerCase());
      case "is":
      case "eq":
        return missing ? false : typeof value === "number" ? n === value : String(actual) === String(value);
      case "is_not":
      case "neq":
        return typeof value === "number" ? n !== value : String(actual) !== String(value);
      case "is_any_of":
        return Array.isArray(value) && value.length ? value.map(String).includes(String(actual)) : true;
      case "is_none_of":
        return Array.isArray(value) ? !value.map(String).includes(String(actual)) : true;
      case "gt":
        return !missing && n > Number(value);
      case "gte":
        return !missing && n >= Number(value);
      case "lt":
        return !missing && n < Number(value);
      case "lte":
        return !missing && n <= Number(value);
      case "between":
      case "not_between": {
        const [from, to] = (value as [number | null, number | null] | undefined) ?? [null, null];
        const inside = !missing && (from == null || n >= Number(from)) && (to == null || n <= Number(to));
        return rule.operator === "between" ? inside : !inside;
      }
      case "empty":
        return missing;
      case "not_empty":
        return !missing;
      default:
        return true;
    }
  })();
  return rule.negated ? !result : result;
}

function isIncomplete(rule: FilterRule) {
  const v = rule.value as unknown;
  if (["empty", "not_empty"].includes(rule.operator)) return false;
  return v === undefined || v === null || v === "" || (Array.isArray(v) && v.every((x) => x === null || x === undefined || x === ""));
}

function matchesNode<T>(row: T, node: FilterNode, accessors?: Accessors<T>): boolean {
  if (node.type === "rule") return isIncomplete(node) ? true : matchesRule(row, node, accessors);
  if (!node.rules.length) return true;
  return node.combinator === "or"
    ? node.rules.some((r) => matchesNode(row, r, accessors))
    : node.rules.every((r) => matchesNode(row, r, accessors));
}

/** Rows that satisfy the whole filter query (incomplete rules are ignored while being edited). */
export function applyFilters<T>(rows: T[], query: FilterQuery, accessors?: Accessors<T>): T[] {
  if (!query.rules.length) return rows;
  return rows.filter((r) => matchesNode(r, query, accessors));
}

/** Field helpers so each table's filters read in a few lines. */
export const textField = (id: string, label: string, placeholder?: string): FilterField => ({
  id,
  label,
  type: "text",
  defaultOperator: "contains",
  placeholder,
});
export const selectField = (id: string, label: string, options: FilterOption[]): FilterField => ({
  id,
  label,
  type: "select",
  defaultOperator: "is_any_of",
  options,
  searchable: options.length > 8,
  placeholder: `Chercher ${label.toLowerCase()}…`,
});
export const numberField = (id: string, label: string): FilterField => ({ id, label, type: "number", defaultOperator: "gte" });
