import tmiLogo from "@/assets/TMI.png";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarHeader,
} from "@/components/ui/sidebar";
import { ThreadList } from "@/components/thread-list.aui";

export function ThreadListSidebar() {
  return (
    <Sidebar>
      <SidebarHeader className="aui-sidebar-header mb-2">
        <a
          href="/"
          aria-label="Tutor home"
          className="flex h-8 items-center gap-2 rounded-md p-2 text-sm leading-none font-semibold outline-hidden ring-sidebar-ring hover:bg-sidebar-accent hover:text-sidebar-accent-foreground active:bg-sidebar-accent active:text-sidebar-accent-foreground focus-visible:ring-2"
        >
          <img className="size-6 shrink-0 object-contain" src={tmiLogo} alt="" width={24} height={24} />
          Tutor
        </a>
      </SidebarHeader>
      <SidebarContent className="aui-sidebar-content px-2">
        <ThreadList />
      </SidebarContent>
      <SidebarFooter className="aui-sidebar-footer border-t">
        <p className="px-2.5 py-2 text-xs text-muted-foreground">
          Chats are saved on the server and linked to this browser.
        </p>
      </SidebarFooter>
    </Sidebar>
  );
}
