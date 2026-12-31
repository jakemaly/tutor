export const threadDateGroupLabel = (date: Date | undefined, now: Date): string => {
  if (!date) return "Older";
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  if (date.getTime() >= startOfToday) return "Today";
  const yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
  if (date.getTime() >= yesterday.getTime()) return "Yesterday";
  const sevenDaysAgo = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 7);
  if (date.getTime() >= sevenDaysAgo.getTime()) return "Previous 7 days";
  return "Older";
};
