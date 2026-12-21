"use client";

import { useQueryClient } from "@tanstack/react-query";
import { ClipboardPlusIcon } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { apiPost } from "@/lib/api";

export type ActionTarget = { kind: "site" | "zone" | "client" | "segment"; target: string; label: string; suggestion: string };

/** "Créer une action" (Livrable 2): an assignable task on a site, zone, customer or segment, kept in the Actions page. */
export function CreateActionButton({ t, size = "sm", variant = "outline" }: { t: ActionTarget; size?: "sm" | "default"; variant?: "outline" | "default" }) {
  const qc = useQueryClient();
  const [open, setOpen] = useState(false);
  const [title, setTitle] = useState(t.suggestion);
  const [owner, setOwner] = useState("");
  const [due, setDue] = useState("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    setBusy(true);
    try {
      await apiPost("/user-actions", { kind: t.kind, target: t.target, target_label: t.label, title, owner: owner || null, due: due || null, note: note || null });
      await qc.invalidateQueries({ queryKey: ["/user-actions"] });
      toast.success("Action créée", { description: `${title} · suivez-la dans Actions › Actions créées.` });
      setOpen(false);
    } catch {
      toast.error("L'action n'a pas pu être créée");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(o) => {
        setOpen(o);
        if (o) setTitle(t.suggestion);
      }}
    >
      <DialogTrigger asChild>
        <Button size={size} variant={variant}>
          <ClipboardPlusIcon /> Créer une action
        </Button>
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Créer une action</DialogTitle>
          <DialogDescription>
            Sur : <span className="text-foreground font-medium">{t.label}</span>
          </DialogDescription>
        </DialogHeader>
        <form
          id="create-action"
          className="flex flex-col gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="ca-title">Action</Label>
            <Input id="ca-title" value={title} onChange={(e) => setTitle(e.target.value)} required />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="ca-owner">Responsable</Label>
              <Input id="ca-owner" value={owner} onChange={(e) => setOwner(e.target.value)} placeholder="Équipe réseau Sud…" />
            </div>
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="ca-due">Échéance</Label>
              <Input id="ca-due" type="date" value={due} onChange={(e) => setDue(e.target.value)} />
            </div>
          </div>
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="ca-note">Note</Label>
            <Textarea id="ca-note" value={note} onChange={(e) => setNote(e.target.value)} rows={3} />
          </div>
        </form>
        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)}>
            Annuler
          </Button>
          <Button type="submit" form="create-action" disabled={busy || !title.trim()}>
            Créer
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
