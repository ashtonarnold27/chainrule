import { useEffect } from "react";

/** The part of the address after the lab: `#shapes?layers=8-8` gives `layers=8-8`. */
export const linked = (hash = location.hash): URLSearchParams => new URLSearchParams(hash.split("?")[1] ?? "");

/** Keeps the address up to date, so that copying it shares what is on the page. */
export function useLink(lab: string, settings: string): void {
  useEffect(() => {
    // Safari refuses more than 100 changes in 30 seconds, which a dragged slider would exceed.
    const timer = setTimeout(() => {
      const hash = settings ? `#${lab}?${settings}` : `#${lab}`;
      // Replacing causes no hashchange event, so the lab is not opened again. A bare address stays bare.
      if (location.hash !== hash && (settings || location.hash)) history.replaceState(null, "", hash);
    }, 250);
    return () => clearTimeout(timer);
  }, [lab, settings]);
}
