import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import {
  ThreadListItemMorePrimitive,
  ThreadListItemPrimitive,
  ThreadListPrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import {
  ArchiveIcon,
  Loader2Icon,
  MoreHorizontalIcon,
  PencilIcon,
  PlusIcon,
  SearchIcon,
  TrashIcon,
} from "lucide-react";
import { threadDateGroupLabel } from "./thread-date";
import { leaveChat } from "@/lib/ui-state";
import { deleteWhiteboardDraft } from "@/lib/whiteboard-draft";
import {
  Fragment,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type FC,
} from "react";

export const ThreadList: FC = () => {
  const aui = useAui();
  const [search, setSearch] = useState("");
  const [showArchived, setShowArchived] = useState(false);
  const loadFailed = useAuiState((s) => Boolean(s.threads.loadError));
  const archivedCount = useAuiState((s) => s.threads.archivedThreadIds.length);
  const hasThreads = useAuiState((s) => s.threads.threadIds.length > 0);
  const isLoading = useAuiState((s) => s.threads.isLoading);

  return (
    <ThreadListPrimitive.Root data-slot="aui_thread-list-root" className="flex flex-col gap-0.5">
      <ThreadListPrimitive.New render={<Button variant="ghost" data-slot="aui_thread-list-new" className="hover:bg-muted data-active:bg-muted h-8 justify-start gap-2 rounded-md px-2.5 text-sm font-normal" onClick={() => leaveChat(() => aui.composer.stopDictation())} />}>
        <PlusIcon className="size-4 shrink-0" />
        New chat
      </ThreadListPrimitive.New>
      {hasThreads && (
        <div data-slot="aui_thread-list-search" className="relative px-0.5 py-1">
          <SearchIcon className="text-muted-foreground pointer-events-none absolute start-3 top-1/2 size-4 -translate-y-1/2" />
          <Input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            aria-label="Search chats"
            placeholder="Search chats"
            className="h-8 border-0 bg-muted/50 ps-8 text-sm shadow-none focus-visible:ring-0 hover:bg-muted"
          />
        </div>
      )}
      <div data-slot="aui_thread-list-items" className="flex flex-col gap-0.5">
        {isLoading ? <ThreadListSkeleton /> : <ThreadListItemGroups searchQuery={hasThreads ? search : ""} />}
      </div>
      <Button
        variant="ghost"
        className="h-8 justify-start gap-2 rounded-md px-2.5 text-xs text-muted-foreground font-normal hover:text-foreground"
        aria-expanded={showArchived}
        aria-controls="archived-chats"
        onClick={() => setShowArchived((shown) => !shown)}
      >
        <ArchiveIcon className="size-4 shrink-0" />
        Archived chats
      </Button>
      {showArchived && (
        <div id="archived-chats" className="flex flex-col gap-0.5">
          {archivedCount === 0 ? !loadFailed && (
            <p className="text-muted-foreground px-2.5 py-2 text-sm">No archived chats</p>
          ) : (
            <ThreadListPrimitive.Items archived components={{ ThreadListItem: ArchivedThreadListItem }} />
          )}
        </div>
      )}
    </ThreadListPrimitive.Root>
  );
};

const subscribeToNextDay = (onDayChange: () => void) => {
  let timeout: number;
  const scheduleNextDay = () => {
    timeout = window.setTimeout(() => {
      onDayChange();
      scheduleNextDay();
    }, new Date().setHours(24, 0, 0, 0) - Date.now());
  };
  scheduleNextDay();
  return () => window.clearTimeout(timeout);
};

const getStartOfToday = () => new Date().setHours(0, 0, 0, 0);

const ThreadListItemGroups: FC<{ searchQuery: string }> = ({ searchQuery }) => {
  const threadIds = useAuiState((s) => s.threads.threadIds);
  const threadItems = useAuiState((s) => s.threads.threadItems);
  const startOfToday = useSyncExternalStore(subscribeToNextDay, getStartOfToday);
  const query = searchQuery.trim().toLowerCase();

  const groups = useMemo(() => {
    const itemsById = new Map(threadItems.map((item) => [item.id, item]));
    const time = (date?: Date) => date?.getTime() ?? Number.MAX_SAFE_INTEGER;
    const matches = threadIds
      .map((id, index) => ({ id, index, item: itemsById.get(id) }))
      .filter(({ item }) => (item?.title || "New chat").toLowerCase().includes(query))
      .sort((a, b) => time(b.item?.lastMessageAt) - time(a.item?.lastMessageAt));
    const byLabel = new Map<string, typeof matches>();
    for (const match of matches) {
      const label = threadDateGroupLabel(match.item?.lastMessageAt, new Date(startOfToday));
      const group = byLabel.get(label);
      if (group) group.push(match);
      else byLabel.set(label, [match]);
    }
    return byLabel;
  }, [threadIds, threadItems, query, startOfToday]);

  if (query && groups.size === 0) {
    return <div data-slot="aui_thread-list-empty" className="text-muted-foreground px-2.5 py-4 text-sm">No chats found</div>;
  }
  return [...groups].map(([label, matches]) => (
    <Fragment key={label}>
      <div data-slot="aui_thread-list-group-label" className="text-muted-foreground px-2.5 pt-3 pb-1 text-xs font-normal">{label}</div>
      {matches.map(({ id, index }) => <ThreadListPrimitive.ItemByIndex key={id} index={index} components={{ ThreadListItem }} />)}
    </Fragment>
  ));
};

const ThreadListSkeleton: FC = () => {
  return (
    <div
      role="status"
      aria-label="Loading chats"
      className="flex flex-col gap-0.5"
    >
      {Array.from({ length: 5 }, (_, i) => (
        <div
          key={i}
          aria-hidden="true"
          data-slot="aui_thread-list-skeleton-wrapper"
          className="flex h-8 items-center px-2.5"
        >
          <Skeleton
            data-slot="aui_thread-list-skeleton"
            className="h-3.5 w-full"
          />
        </div>
      ))}
    </div>
  );
};

const ThreadListItem: FC = () => {
  const aui = useAui();
  const isRunning = useAuiState((s) => s.threadListItem.isRunning);
  const [isRenaming, setIsRenaming] = useState(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const restoreFocusRef = useRef(false);

  useEffect(() => {
    if (isRenaming || !restoreFocusRef.current) return;
    restoreFocusRef.current = false;
    triggerRef.current?.focus();
  }, [isRenaming]);

  return (
    <ThreadListItemPrimitive.Root
      data-slot="aui_thread-list-item"
      className="group hover:bg-muted focus-visible:bg-muted data-active:bg-muted has-focus-visible:bg-muted has-data-[state=open]:bg-muted relative flex h-8 items-center rounded-md transition-colors focus-visible:outline-none"
    >
      {isRenaming ? (
        <ThreadListItemRename
          onDone={(restoreFocus) => {
            restoreFocusRef.current = restoreFocus;
            setIsRenaming(false);
          }}
        />
      ) : (
        <ThreadListItemPrimitive.Trigger
          ref={triggerRef}
          onClick={() => leaveChat(() => aui.composer.stopDictation())}
          data-slot="aui_thread-list-item-trigger"
          className="focus-visible:ring-ring/50 flex h-full min-w-0 flex-1 items-center rounded-md px-2.5 text-start text-sm outline-none group-hover:pe-9 group-has-focus-visible:pe-9 group-has-data-[state=open]:pe-9 group-data-active:pe-9 focus-visible:ring-1"
        >
          {isRunning && (
            <Loader2Icon
              aria-hidden
              data-slot="aui_thread-list-item-running"
              className="text-muted-foreground me-1.5 size-3.5 shrink-0 animate-spin"
            />
          )}
          <span
            data-slot="aui_thread-list-item-title"
            className="min-w-0 flex-1 truncate"
          >
            <ThreadListItemPrimitive.Title fallback="New Chat" />
          </span>
          {isRunning && <span className="sr-only">Running</span>}
        </ThreadListItemPrimitive.Trigger>
      )}
      <ThreadListItemMore onRename={() => setIsRenaming(true)} />
    </ThreadListItemPrimitive.Root>
  );
};

const ArchivedThreadListItem: FC = () => (
  <ThreadListItemPrimitive.Root
    data-slot="aui_thread-list-item"
    className="hover:bg-muted flex min-h-8 items-center gap-2 rounded-md px-2.5 text-sm"
  >
    <span className="min-w-0 flex-1 truncate">
      <ThreadListItemPrimitive.Title fallback="New Chat" />
    </span>
    <ThreadListItemPrimitive.Unarchive render={<Button variant="ghost" size="sm" className="h-7 px-2" />}>
      Restore
    </ThreadListItemPrimitive.Unarchive>
  </ThreadListItemPrimitive.Root>
);

const ThreadListItemRename: FC<{
  onDone: (restoreFocus: boolean) => void;
}> = ({ onDone }) => {
  const aui = useAui();
  const title = useAuiState((s) => s.threadListItem.title) ?? "";
  const [value, setValue] = useState(title);
  const inputRef = useRef<HTMLInputElement>(null);
  const settledRef = useRef(false);

  useEffect(() => {
    inputRef.current?.select();
  }, []);

  const commit = (restoreFocus: boolean) => {
    if (settledRef.current) return;
    settledRef.current = true;

    const next = value.trim();
    if (!next || next === title) {
      onDone(restoreFocus);
      return;
    }

    // Deferred so a synchronous throw lands on the rejection path too.
    Promise.resolve()
      .then(() => aui.threadListItem.rename(next))
      .then(
        () => onDone(restoreFocus),
        () => {
          settledRef.current = false;
          if (restoreFocus) inputRef.current?.focus();
        },
      );
  };

  const cancel = () => {
    if (settledRef.current) return;
    settledRef.current = true;
    onDone(true);
  };

  return (
    <Input
      ref={inputRef}
      autoFocus
      data-slot="aui_thread-list-item-rename"
      aria-label="Rename chat"
      value={value}
      className="h-7 min-w-0 flex-1 ps-2.5 pe-9 text-sm"
      onChange={(event) => setValue(event.target.value)}
      onBlur={() => commit(false)}
      onKeyDown={(event) => {
        if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229)
          return;
        if (event.key === "Enter") {
          event.preventDefault();
          commit(true);
        } else if (event.key === "Escape") {
          event.preventDefault();
          cancel();
        }
      }}
    />
  );
};

const ThreadListItemMore: FC<{ onRename: () => void }> = ({ onRename }) => {
  const threadListItemId = useAuiState((s) => s.threadListItem.id);
  return (
    <ThreadListItemMorePrimitive.Root sharedFocusGroup>
      <ThreadListItemMorePrimitive.Trigger render={<Button variant="ghost" size="icon" data-slot="aui_thread-list-item-more" className="data-[state=open]:bg-accent absolute end-1.5 top-1/2 size-6 -translate-y-1/2 p-0 opacity-0 group-hover:opacity-100 group-has-focus-visible:opacity-100 group-data-active:opacity-100 data-[state=open]:opacity-100" />}><MoreHorizontalIcon className="size-3.5" /><span className="sr-only">More options</span></ThreadListItemMorePrimitive.Trigger>
      <ThreadListItemMorePrimitive.Content
        side="right"
        align="start"
        sideOffset={6}
        data-slot="aui_thread-list-item-more-content"
        className="bg-popover text-popover-foreground data-[state=open]:fade-in-0 data-[state=open]:animate-in data-[state=closed]:fade-out-0 data-[state=closed]:animate-out duration-250 ease-out z-50 min-w-32 overflow-hidden rounded-xl border p-1.5"
      >
        <ThreadListItemMorePrimitive.Item
          data-slot="aui_thread-list-item-more-item"
          className="hover:bg-accent hover:text-accent-foreground focus:bg-accent focus:text-accent-foreground flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-sm outline-none select-none"
          onSelect={onRename}
        >
          <PencilIcon className="size-4" />
          Rename
        </ThreadListItemMorePrimitive.Item>
        <ThreadListItemPrimitive.Archive render={<ThreadListItemMorePrimitive.Item data-slot="aui_thread-list-item-more-item" className="hover:bg-accent hover:text-accent-foreground focus:bg-accent focus:text-accent-foreground flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-sm outline-none select-none" />}><ArchiveIcon className="size-4" />Archive
                        </ThreadListItemPrimitive.Archive>
        <ThreadListItemPrimitive.Delete render={<ThreadListItemMorePrimitive.Item data-slot="aui_thread-list-item-more-item" className="text-destructive hover:bg-destructive/10 hover:text-destructive focus:bg-destructive/10 focus:text-destructive flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-sm outline-none select-none" onSelect={() => deleteWhiteboardDraft(threadListItemId)} />}><TrashIcon className="size-4" />Delete
                        </ThreadListItemPrimitive.Delete>
      </ThreadListItemMorePrimitive.Content>
    </ThreadListItemMorePrimitive.Root>
  );
};
