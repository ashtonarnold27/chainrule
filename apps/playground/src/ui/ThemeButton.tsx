import { isDark, usePalette } from "./palette.ts";

export function ThemeButton() {
  usePalette(); // Redraws when the theme changes from elsewhere.
  const next = isDark() ? "light" : "dark";
  const change = (): void => {
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("chainrule-theme", next);
    } catch {
      // Private windows may refuse. The theme still changes for this visit.
    }
  };
  return (
    <button type="button" className="quiet" onClick={change}>
      {next === "dark" ? "Dark" : "Light"}
    </button>
  );
}
