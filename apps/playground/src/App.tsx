import { lazy, Suspense, useEffect, useRef, useState, type ComponentType } from "react";
import { ThemeButton } from "./ui/ThemeButton.tsx";

const LABS: { id: string; title: string; Lab: ComponentType }[] = [
  { id: "shapes", title: "Shapes", Lab: lazy(() => import("./labs/shapes/Shapes.tsx")) },
  { id: "digits", title: "Digits", Lab: lazy(() => import("./labs/digits/Digits.tsx")) },
  { id: "handwriting", title: "Handwriting", Lab: lazy(() => import("./labs/handwriting/Handwriting.tsx")) },
  { id: "text", title: "Text", Lab: lazy(() => import("./labs/text/Text.tsx")) },
  { id: "lookup", title: "Lookup", Lab: lazy(() => import("./labs/lookup/Lookup.tsx")) },
  { id: "addition", title: "Addition", Lab: lazy(() => import("./labs/addition/Addition.tsx")) },
  { id: "optimizers", title: "Optimizers", Lab: lazy(() => import("./labs/optimizers/Optimizers.tsx")) },
  { id: "calculus", title: "Calculus", Lab: lazy(() => import("./labs/calculus/Calculus.tsx")) },
];

const fromHash = (): string => {
  const id = location.hash.slice(1).split("?")[0];
  return LABS.some((l) => l.id === id) ? id : LABS[0]!.id;
};

export function App() {
  const [id, setId] = useState(fromHash);
  /** How often the address was changed from outside, by a link or by hand. Each time opens the lab afresh. */
  const [visits, setVisits] = useState(0);
  useEffect(() => {
    const follow = (): void => {
      setId(fromHash());
      setVisits((n) => n + 1);
    };
    window.addEventListener("hashchange", follow);
    return () => window.removeEventListener("hashchange", follow);
  }, []);
  const here = useRef<HTMLAnchorElement>(null);
  // On a narrow screen the row of labs scrolls sideways.
  useEffect(() => {
    here.current?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [id]);
  const { Lab, title } = LABS.find((l) => l.id === id)!;
  return (
    <>
      <header className="top">
        <a className="brand" href="#shapes">
          <svg viewBox="0 0 34 26" aria-hidden="true">
            <path d="M6 7 28 5M6 7l22 14M6 19 28 5M6 19l22 2" />
            <circle className="neg" cx="6" cy="7" r="4.5" />
            <circle className="pos" cx="6" cy="19" r="4.5" />
            <circle className="pos" cx="28" cy="5" r="4.5" />
            <circle className="neg" cx="28" cy="21" r="4.5" />
          </svg>
          Chainrule
        </a>
        <nav aria-label="Labs">
          {LABS.map((l) => (
            <a key={l.id} ref={l.id === id ? here : undefined} href={`#${l.id}`} aria-current={l.id === id ? "page" : undefined}>
              {l.title}
            </a>
          ))}
        </nav>
        <ThemeButton />
      </header>
      <main aria-label={`${title} lab`}>
        <Suspense fallback={<p className="waiting">Opening the lab…</p>}>
          <Lab key={visits} />
        </Suspense>
      </main>
      <footer>
        <p>
          Everything here runs on your own computer, with a machine learning library written from scratch.
          Nothing you draw or type is sent anywhere.
        </p>
        <a href="https://github.com/ashtonarnold27/chainrule">Read the source</a>
      </footer>
    </>
  );
}
