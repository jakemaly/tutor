import { useEffect, useRef, useState } from "react";
import { XIcon } from "lucide-react";
import "./image-preview.css";

import { safeImageSource } from "@/lib/attachments";

export function ImagePreview({ src, file, name, compact = false }: { src?: string; file?: File; name: string; compact?: boolean }) {
  const [localUrl, setLocalUrl] = useState<string>();
  const [failed, setFailed] = useState(false);
  const [open, setOpen] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setLocalUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  const source = safeImageSource(file ? localUrl : src);
  useEffect(() => { setFailed(false); }, [source]);
  useEffect(() => {
    if (!open) return;
    const button = trigger.current;
    dialog.current?.showModal?.();
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") setOpen(false); };
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("keydown", onKey); button?.focus(); };
  }, [open]);
  if (file && !localUrl) return null;
  if (!source || failed) return <span className="image-preview-unavailable">Image unavailable: {name}</span>;
  return <>
    <button ref={trigger} type="button" className={`image-preview${compact ? " image-preview-compact" : ""}`} aria-label={`Enlarge ${name}`} onClick={() => setOpen(true)}>
      <img referrerPolicy="no-referrer" src={source} alt={name} onError={() => setFailed(true)} />
    </button>
    {open && <dialog ref={dialog} className="image-preview-dialog" aria-label={name} onCancel={(event) => { event.preventDefault(); setOpen(false); }} onClick={(event) => { if (event.target === event.currentTarget) setOpen(false); }}>
      <button type="button" className="image-preview-close" aria-label="Close image" onClick={() => setOpen(false)}><XIcon aria-hidden="true" /></button>
      <img referrerPolicy="no-referrer" src={source} alt={name} onError={() => { setOpen(false); setFailed(true); }} />
    </dialog>}
  </>;
}
