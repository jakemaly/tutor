export const threadDateGroupLabel = (date: Date | undefined, now: Date): string => {
  const daysAgo = (days: number) => new Date(now.getFullYear(), now.getMonth(), now.getDate() - days);
  if (!date || date >= daysAgo(0)) return "Today";
  if (date >= daysAgo(1)) return "Yesterday";
  return date >= daysAgo(7) ? "Previous 7 days" : "Older";
};
