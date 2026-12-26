'use client';

import { useState } from 'react';
import Image from 'next/image';
import { Check, Copy } from 'lucide-react';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { publicAsset } from '@/lib/site';

const install = `git clone https://github.com/tzii/Pefforza_4.git
cd Pefforza_4
python -m venv .venv
source .venv/bin/activate
pip install -e .`;

const modes = [
  {
    id: 'desktop',
    label: 'Desktop',
    description:
      'Opens the game in a window, with undo, hints, and practice lessons.',
    command: 'pefforza-gui --difficulty hard',
  },
  {
    id: 'terminal',
    label: 'Terminal',
    description: 'Plays in the terminal. Add --voice for spoken commentary.',
    command: 'pefforza-cli --difficulty impossible',
  },
  {
    id: 'physical',
    label: 'Physical board',
    description:
      'Needs a webcam and a real board. Press Enter to accept the detected board, and Q to quit.',
    command: 'pefforza-physical --difficulty impossible --watch',
  },
];

function Command({ command, label }: { command: string; label: string }) {
  const [status, setStatus] = useState<'idle' | 'copied' | 'failed'>('idle');
  async function copy() {
    try {
      await navigator.clipboard.writeText(command);
      setStatus('copied');
    } catch {
      setStatus('failed');
    }
  }
  return (
    <div className="command">
      <pre>
        <code>{command}</code>
      </pre>
      <button
        type="button"
        className="button"
        onClick={copy}
        aria-label={label}
      >
        {status === 'copied' ? <Check size={16} /> : <Copy size={16} />}
        {status === 'copied' ? 'Copied' : 'Copy'}
      </button>
      <output className={status === 'failed' ? 'command-error' : 'sr-only'}>
        {status === 'failed'
          ? 'Copying failed. Select the text and copy it yourself.'
          : status === 'copied'
            ? 'Copied to clipboard.'
            : ''}
      </output>
    </div>
  );
}

export function Install() {
  return (
    <section id="get-started" className="page-section install">
      <Image
        unoptimized
        className="install-art"
        src={publicAsset('/images/pefforza-hero.webp')}
        alt="Blue Connect Four board on a stand, partly filled with red and yellow discs"
        width="1536"
        height="1024"
        loading="lazy"
      />
      <div className="install-steps">
        <h2>Run the Python version</h2>
        <h3>Install</h3>
        <p>
          Requires Python 3.10 to 3.13. On Windows, replace the fourth line with{' '}
          <code>.venv\Scripts\activate</code>.
        </p>
        <Command command={install} label="Copy install commands" />
        <h3>Play</h3>
        <Tabs defaultValue="desktop" className="modes">
          <TabsList className="mode-list" aria-label="Way to play">
            {modes.map((mode) => (
              <TabsTrigger key={mode.id} value={mode.id} className="mode-tab">
                {mode.label}
              </TabsTrigger>
            ))}
          </TabsList>
          {modes.map((mode) => (
            <TabsContent
              key={mode.id}
              value={mode.id}
              keepMounted
              className="mode-panel"
            >
              <p>{mode.description}</p>
              <Command
                command={mode.command}
                label={`Copy ${mode.label.toLowerCase()} command`}
              />
            </TabsContent>
          ))}
        </Tabs>
      </div>
    </section>
  );
}
