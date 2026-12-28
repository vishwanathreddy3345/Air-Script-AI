import { createFileRoute } from "@tanstack/react-router";
import { AirWriter } from "@/components/AirWriter";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Air Writing Recognition" },
      { name: "description", content: "Write letters and numbers in the air using your index finger and webcam." },
      { property: "og:title", content: "Air Writing Recognition" },
      { property: "og:description", content: "Write in the air. Recognize in real time." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

function Index() {
  return (
    <main className="mx-auto min-h-screen max-w-6xl px-4 py-10 font-sans sm:px-6">
      <header className="mb-8 text-center">
        <h1 className="text-3xl font-bold tracking-tight text-foreground sm:text-4xl">Air Writing Recognition</h1>
        <p className="mt-2 text-muted-foreground">Write in the air. Recognize in real time.</p>
      </header>
      <AirWriter />
    </main>
  );
}
