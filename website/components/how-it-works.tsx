import { cols, human, rows } from '@/lib/game';
import {
  exampleBestColumn,
  exampleBoard,
  exampleOutcomes,
} from '@/lib/example';

type Point = [x: number, y: number];

const width = 420;
const height = 372;
const cell = 52;
const left = (width - cols * cell) / 2;
const top = 50;
const radius = 20;

// Board corners as a webcam would see them: top left, top right, bottom
// right, bottom left.
const camera: Point[] = [
  [52, 82],
  [360, 40],
  [390, 326],
  [30, 294],
];

/** Map board coordinates (0-1) into the camera view. */
function project(u: number, v: number): Point {
  const [tl, tr, br, bl] = camera;
  const mix = (axis: 0 | 1) =>
    (1 - v) * ((1 - u) * tl[axis] + u * tr[axis]) +
    v * ((1 - u) * bl[axis] + u * br[axis]);
  return [mix(0), mix(1)];
}

const points = (list: Point[]) =>
  list.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');

const discClass = (value: number) =>
  value ? (value === human ? 'fig-red' : 'fig-yellow') : 'fig-hole';

function Figure({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <>
      <svg
        viewBox={`${left - 6} 0 ${cols * cell + 12} ${height}`}
        aria-hidden="true"
      >
        {children}
      </svg>
      <span className="sr-only">{label}</span>
    </>
  );
}

function DetectionFigure() {
  return (
    <Figure label="A board seen at an angle. Its outline and four corners are marked, and every disc is labelled R for red or Y for yellow.">
      <polygon className="fig-board" points={points(camera)} />
      {exampleBoard.map((value, i) => {
        const u = ((i % cols) + 0.5) / cols;
        const v = (Math.floor(i / cols) + 0.5) / rows;
        const [x, y] = project(u, v);
        const outline = Array.from({ length: 28 }, (_, k): Point => {
          const angle = (k / 28) * 2 * Math.PI;
          return project(
            u + (Math.cos(angle) * 0.385) / cols,
            v + (Math.sin(angle) * 0.385) / rows,
          );
        });
        return (
          <g key={i}>
            <polygon className={discClass(value)} points={points(outline)} />
            {value !== 0 && (
              <text className="fig-letter" x={x} y={y + 5}>
                {value === human ? 'R' : 'Y'}
              </text>
            )}
          </g>
        );
      })}
      <polygon className="fig-outline" points={points(camera)} />
      {camera.map(([x, y]) => (
        <rect
          key={x}
          className="fig-corner"
          x={x - 6}
          y={y - 6}
          width="12"
          height="12"
        />
      ))}
    </Figure>
  );
}

function FrontBoard({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <Figure label={label}>
      <rect
        className="fig-board"
        x={left - 6}
        y={top - 6}
        width={cols * cell + 12}
        height={rows * cell - 28}
        rx="8"
      />
      {exampleBoard.map((value, i) => (
        <circle
          key={i}
          className={discClass(value)}
          cx={columnX(i % cols)}
          cy={rowY(Math.floor(i / cols))}
          r={radius}
        />
      ))}
      {children}
    </Figure>
  );
}

const rowStep = 46;
const columnX = (column: number) => left + (column + 0.5) * cell;
const rowY = (row: number) => top + (row + 0.5) * rowStep;
const landingRow =
  Array.from({ length: rows }, (_, row) => row).findLast(
    (row) => exampleBoard[row * cols + exampleBestColumn] === 0,
  ) ?? 0;

function MoveFigure() {
  return (
    <FrontBoard
      label={`The same position with the result of each yellow move: ${exampleOutcomes
        .map((outcome, i) => `column ${i + 1} ${outcome.toLowerCase()}`)
        .join(', ')}.`}
    >
      {exampleOutcomes.map((outcome, i) => (
        <text
          key={i}
          className={
            i === exampleBestColumn ? 'fig-outcome fig-best' : 'fig-outcome'
          }
          x={columnX(i)}
          y={height - 14}
        >
          {outcome}
        </text>
      ))}
    </FrontBoard>
  );
}

function GuidanceFigure() {
  const x = columnX(exampleBestColumn);
  return (
    <FrontBoard
      label={`The same position with an arrow above column ${exampleBestColumn + 1}, showing where to put the yellow disc.`}
    >
      <path
        className="fig-arrow"
        d={`M${x} 4V34M${x - 11} 23L${x} 35L${x + 11} 23`}
      />
      <circle
        className="fig-target"
        cx={x}
        cy={rowY(landingRow)}
        r={radius - 2}
      />
    </FrontBoard>
  );
}

const steps = [
  {
    title: 'It finds the board',
    text: 'In the Python version, OpenCV locates the grid of holes in the webcam image and reads each one as red, yellow, or empty. So far this has been tested on rendered scenes, without real camera footage.',
    Illustration: DetectionFigure,
  },
  {
    title: 'It picks a move',
    text: 'Easy plays at random. Medium takes a win or blocks yours. Hard searches a few moves ahead. Impossible uses stored opening moves, then solves the position to find which columns win, draw, or lose.',
    Illustration: MoveFigure,
  },
  {
    title: 'It shows you where to play',
    text: 'On a physical board, an arrow on the camera view points to the column. You place the disc for the AI. It can also say the move out loud.',
    Illustration: GuidanceFigure,
  },
];

export function HowItWorks() {
  return (
    <section id="how-it-works" className="page-section">
      <h2>How it works</h2>
      <ol className="steps">
        {steps.map(({ title, text, Illustration }) => (
          <li key={title}>
            <Illustration />
            <h3>{title}</h3>
            <p>{text}</p>
          </li>
        ))}
      </ol>
      <a
        className="text-link"
        href="https://github.com/tzii/Pefforza_4/blob/main/docs/PROJECT_DEEP_DIVE.md"
      >
        Read the technical documentation
      </a>
    </section>
  );
}
