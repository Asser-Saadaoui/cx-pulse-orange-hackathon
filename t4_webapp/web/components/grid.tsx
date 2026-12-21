"use client";

import { useTable, type ColumnDef, type PaginationState, type SortingState } from "@tanstack/react-table";
import { InfoIcon } from "lucide-react";
import { useMemo, useState } from "react";

import {
  DataGrid,
  DataGridContainer,
  dataGridFeatures,
  type DataGridFeatures,
} from "@/components/reui/data-grid/data-grid";
import { DataGridColumnHeader } from "@/components/reui/data-grid/data-grid-column-header";
import { DataGridPagination } from "@/components/reui/data-grid/data-grid-pagination";
import { DataGridScrollArea } from "@/components/reui/data-grid/data-grid-scroll-area";
import { DataGridTable } from "@/components/reui/data-grid/data-grid-table";
import { Filters } from "@/components/reui/filters/filters";
import { createFilterQuery } from "@/components/reui/filters/filters-query";
import type { FilterQuery } from "@/components/reui/filters/filters-types";
import { applyFilters, FR_FILTER_LABELS, FR_OPERATOR_LABELS, type TableFilters } from "@/components/table-filters";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";

export type Col<T extends object> = ColumnDef<DataGridFeatures, T>;

const FR_LABELS = {
  sortAscending: "Croissant",
  sortDescending: "Décroissant",
  loading: "Chargement…",
  empty: "Aucune donnée",
  rowsPerPage: "Lignes par page",
  paginationInfo: ({ from, to, count }: { from: number; to: number; count: number }) => `${from} – ${to} sur ${count}`,
  previousPage: "Page précédente",
  nextPage: "Page suivante",
  goToPage: (page: number) => `Aller à la page ${page}`,
  columnsMenu: "Colonnes",
};

/** Sortable + paginated ReUI data grid over an in-memory array. */
export function Grid<T extends object>({
  data,
  columns,
  rowId,
  pageSize = 10,
  initialSort,
  loading,
  filters,
}: {
  data: T[];
  columns: Col<T>[];
  rowId: (r: T) => string;
  pageSize?: number;
  initialSort?: SortingState;
  loading?: boolean;
  /** Filter bar above the table (ReUI filters): which columns can be filtered and how to read them. */
  filters?: TableFilters<T>;
}) {
  const [pagination, setPagination] = useState<PaginationState>({ pageIndex: 0, pageSize });
  const [sorting, setSorting] = useState<SortingState>(initialSort ?? []);
  const [query, setQuery] = useState<FilterQuery>(() => createFilterQuery([]));
  // filter first, so sorting, paging and the record count all apply to what is left
  const rows = useMemo(() => (filters ? applyFilters(data, query, filters.accessors) : data), [data, query, filters]);
  // every column gets a shimmer bar while loading, unless it defines its own meta.skeleton
  const cols = useMemo(
    () =>
      columns.map((c) =>
        c.meta?.skeleton ? c : { ...c, meta: { ...c.meta, skeleton: <Skeleton className="h-4 w-[70%] max-w-40" /> } },
      ),
    [columns],
  );
  const table = useTable({
    features: dataGridFeatures,
    columns: cols,
    data: rows,
    pageCount: Math.ceil(rows.length / pagination.pageSize),
    getRowId: rowId,
    state: { pagination, sorting },
    onPaginationChange: setPagination,
    onSortingChange: setSorting,
  });
  return (
    <DataGrid
      table={table}
      recordCount={rows.length}
      isLoading={loading}
      i18n={{ labels: FR_LABELS }}
      emptyMessage={query.rules.length ? "Aucune ligne ne correspond à ces filtres" : undefined}
    >
      <div className="w-full space-y-2.5">
        {filters && (
          <div className="flex flex-wrap items-center gap-2">
            <Filters
              fields={filters.fields}
              query={query}
              onQueryChange={(next) => {
                setQuery(next);
                setPagination((p) => ({ ...p, pageIndex: 0 }));
              }}
              labels={FR_FILTER_LABELS}
              operatorLabels={FR_OPERATOR_LABELS}
              showClear
            />
            {query.rules.length > 0 && (
              <span className="text-muted-foreground ml-auto text-xs tabular-nums">
                {rows.length.toLocaleString("fr-FR")} sur {data.length.toLocaleString("fr-FR")} lignes
              </span>
            )}
          </div>
        )}
        <DataGridContainer>
          <DataGridScrollArea>
            <DataGridTable />
          </DataGridScrollArea>
        </DataGridContainer>
        <DataGridPagination />
      </div>
    </DataGrid>
  );
}

/** Sortable column header; `hint` adds an info icon that explains the term on hover or focus. */
export function header<T extends object>(title: string, hint?: string): Col<T>["header"] {
  // eslint-disable-next-line react/display-name
  return ({ column }) => (
    <div className="flex w-full min-w-0 items-center gap-0.5">
      <DataGridColumnHeader title={title} column={column} className="min-w-0 shrink" />
      {hint && (
        <Tooltip>
          <TooltipTrigger asChild>
            <button type="button" aria-label={`${title} : ${hint}`} className="text-muted-foreground hover:text-foreground shrink-0 rounded p-0.5">
              <InfoIcon className="size-3.5" aria-hidden />
            </button>
          </TooltipTrigger>
          <TooltipContent className="max-w-xs">{hint}</TooltipContent>
        </Tooltip>
      )}
    </div>
  );
}
