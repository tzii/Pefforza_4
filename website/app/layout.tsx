import type { Metadata } from 'next';
import { publicAsset, siteUrl } from '@/lib/site';
import '@fontsource-variable/space-grotesk';
import '@fontsource/space-mono/400.css';
import './globals.css';

export const metadata: Metadata = {
  title: 'Pefforza 4: play Connect Four against an AI',
  description:
    'Play Connect Four against an AI in your browser, at four difficulty levels. The open-source Python version also supports a webcam and a physical board.',
  metadataBase: new URL(siteUrl),
  alternates: { canonical: siteUrl },
  openGraph: {
    title: 'Pefforza 4: play Connect Four against an AI',
    description:
      'Choose a difficulty and drop a disc. The Python version also supports a webcam and a physical board.',
    type: 'website',
    url: siteUrl,
    images: [new URL('images/pefforza-hero.webp', siteUrl).href],
  },
  icons: { icon: publicAsset('/favicon.svg') },
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="dark">
      <head>
        <noscript>
          <style>{`.game-actions,.game-status,.game-instructions,.mode-list,.command .button{display:none!important}@layer base{.mode-panel[hidden]{display:block!important}}`}</style>
        </noscript>
      </head>
      <body>{children}</body>
    </html>
  );
}
