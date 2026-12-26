import { HowItWorks } from '@/components/how-it-works';
import { Install } from '@/components/install';
import { Playground } from '@/components/playground';

const repo = 'https://github.com/tzii/Pefforza_4';

export default function Home() {
  return (
    <>
      <a className="skip-link" href="#play">
        Skip to the game
      </a>
      <header className="site-header">
        <a href="#top" className="wordmark" aria-label="Pefforza 4 home">
          <span className="brand-mark" aria-hidden="true">
            <i />
            <i />
            <i />
            <i />
          </span>
          pefforza<span className="brand-four">4</span>
        </a>
        <nav aria-label="Main navigation">
          <a href="#how-it-works">How it works</a>
          <a href="#get-started">Install</a>
          <a href={repo}>GitHub</a>
        </nav>
      </header>
      <main id="top">
        <section id="play" className="play" aria-labelledby="play-title">
          <div className="play-intro">
            <h1 id="play-title">Play Connect Four against an AI.</h1>
            <p>
              Choose a difficulty and drop a disc. The Python version also
              supports a webcam and a physical board.
            </p>
          </div>
          <Playground />
        </section>
        <HowItWorks />
        <Install />
      </main>
      <footer className="site-footer">
        <a href="https://tzii.github.io/">Made by tzii</a>
        <a href={`${repo}/blob/main/LICENSE`}>AGPL-3.0 license</a>
      </footer>
    </>
  );
}
