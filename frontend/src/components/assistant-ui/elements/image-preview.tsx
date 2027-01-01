import { useEffect, useRef, useState } from "react";
import { XIcon } from "lucide-react";
import "./image-preview.css";

import { useObjectUrl } from "@/hooks/use-object-url";
import { safeImageSource } from "@/lib/attachments";

export function ImagePreview({ src, file, name, compact = false }: { src?: string; file?: File; name: string; compact?: boolean }) {
  const localUrl = useObjectUrl(file);
  const [failedSource, setFailedSource] = useState<string>();
  const [open, setOpen] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  useEffect(() => { if (open) dialog.current?.showModal(); }, [open]);
  const source = safeImageSource(file ? localUrl : src);
  if (file && !localUrl) return null;
  if (!source || failedSource === source) return <span className="image-preview-unavailable">Image unavailable: {name}</span>;
  const close = () => dialog.current?.close();
  return <>
    <button ref={trigger} type="button" className={`image-preview${compact ? " image-preview-compact" : ""}`} aria-label={`Enlarge ${name}`} onClick={(event) => { event.preventDefault(); setOpen(true); }}>
      <img referrerPolicy="no-referrer" src={source} alt={name} onError={() => setFailedSource(source)} />
    </button>
    {open && <dialog ref={dialog} className="image-preview-dialog" aria-label={name} onClose={() => { setOpen(false); trigger.current?.focus(); }} onClick={(event) => { event.preventDefault(); if (event.target === event.currentTarget) close(); }}>
      <button type="button" className="image-preview-close" aria-label="Close image" onClick={close}><XIcon aria-hidden="true" /></button>
      <img referrerPolicy="no-referrer" src={source} alt={name} />
    </dialog>}
  </>;
}
