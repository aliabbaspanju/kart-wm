import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "kart-wm — a SuperTuxKart race drawn by a world model",
  description:
    "Drive SuperTuxKart's Lighthouse track from the keyboard. No game engine runs: a world model generates every frame from the keys you hold.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}
