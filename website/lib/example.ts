// The position shown in all three "How it works" figures. The outcomes are the
// exact result of each AI (yellow) move; tests/game.test.ts re-solves them.
import { ai, drop, human, newBoard } from './game';

const moves = [2, 6, 3, 0, 0, 6, 6, 3, 1, 5, 5, 4, 1, 0, 0, 2, 4];

export const exampleBoard = moves.reduce((board, column, i) => {
  const next = drop(board, column, i % 2 ? ai : human);
  if (!next) throw new Error('The example position has an illegal move.');
  return next;
}, newBoard());

export const exampleOutcomes = [
  'Loss',
  'Loss',
  'Loss',
  'Win',
  'Draw',
  'Draw',
  'Loss',
] as const;

export const exampleBestColumn = exampleOutcomes.indexOf('Win');
