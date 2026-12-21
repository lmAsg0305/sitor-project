import React, { useEffect, useReducer, useState } from 'react';

type Operator = '+' | '-' | '*' | '/' | null;

interface State {
  display: string;        // 当前显示
  prev: number | null;    // 已存储的操作数
  op: Operator;           // 待执行的操作符
  waitingForOperand: boolean; // 下一个数字是否开始新的输入
  expression: string;     // 上方的小字表达式
}

type Action =
  | { type: 'digit'; digit: string }
  | { type: 'dot' }
  | { type: 'operator'; op: Exclude<Operator, null> }
  | { type: 'equals' }
  | { type: 'clear' }
  | { type: 'backspace' }
  | { type: 'negate' }
  | { type: 'percent' };

const initialState: State = {
  display: '0',
  prev: null,
  op: null,
  waitingForOperand: false,
  expression: '',
};

function compute(a: number, b: number, op: Operator): number {
  switch (op) {
    case '+': return a + b;
    case '-': return a - b;
    case '*': return a * b;
    case '/': return b === 0 ? NaN : a / b;
    default: return b;
  }
}

function format(n: number): string {
  if (Number.isNaN(n)) return '错误';
  if (!Number.isFinite(n)) return '错误';
  // 避免浮点误差和过长的数字
  const str = String(Math.round(n * 1e12) / 1e12);
  return str.length > 14 ? n.toExponential(6) : str;
}

function reducer(state: State, action: Action): State {
  const { display, prev, op, waitingForOperand } = state;

  switch (action.type) {
    case 'digit': {
      if (waitingForOperand || display === '错误') {
        return { ...state, display: action.digit, waitingForOperand: false };
      }
      const next = display === '0' ? action.digit : display + action.digit;
      return { ...state, display: next.slice(0, 14) };
    }
    case 'dot': {
      if (waitingForOperand || display === '错误') {
        return { ...state, display: '0.', waitingForOperand: false };
      }
      if (display.includes('.')) return state;
      return { ...state, display: display + '.' };
    }
    case 'operator': {
      if (display === '错误') return state;
      const current = parseFloat(display);
      if (prev !== null && op && !waitingForOperand) {
        const result = compute(prev, current, op);
        return {
          display: format(result),
          prev: result,
          op: action.op,
          waitingForOperand: true,
          expression: `${format(result)} ${action.op}`,
        };
      }
      return {
        ...state,
        prev: current,
        op: action.op,
        waitingForOperand: true,
        expression: `${display} ${action.op}`,
      };
    }
    case 'equals': {
      if (display === '错误') return state;
      if (prev === null || op === null) return state;
      const current = parseFloat(display);
      const result = compute(prev, current, op);
      return {
        display: format(result),
        prev: null,
        op: null,
        waitingForOperand: true,
        expression: `${format(prev)} ${op} ${format(current)} =`,
      };
    }
    case 'clear':
      return initialState;
    case 'backspace': {
      if (waitingForOperand || display === '错误') return state;
      const next = display.length > 1 ? display.slice(0, -1) : '0';
      return { ...state, display: next === '-' || next === '' ? '0' : next };
    }
    case 'negate': {
      if (display === '错误' || display === '0') return state;
      return {
        ...state,
        display: display.startsWith('-') ? display.slice(1) : '-' + display,
      };
    }
    case 'percent': {
      if (display === '错误') return state;
      return { ...state, display: format(parseFloat(display) / 100) };
    }
    default:
      return state;
  }
}

const keys: { label: string; action: Action; className?: string }[] = [
  { label: 'C', action: { type: 'clear' }, className: 'fn' },
  { label: '⌫', action: { type: 'backspace' }, className: 'fn' },
  { label: '%', action: { type: 'percent' }, className: 'fn' },
  { label: '÷', action: { type: 'operator', op: '/' }, className: 'op' },
  { label: '7', action: { type: 'digit', digit: '7' } },
  { label: '8', action: { type: 'digit', digit: '8' } },
  { label: '9', action: { type: 'digit', digit: '9' } },
  { label: '×', action: { type: 'operator', op: '*' }, className: 'op' },
  { label: '4', action: { type: 'digit', digit: '4' } },
  { label: '5', action: { type: 'digit', digit: '5' } },
  { label: '6', action: { type: 'digit', digit: '6' } },
  { label: '−', action: { type: 'operator', op: '-' }, className: 'op' },
  { label: '1', action: { type: 'digit', digit: '1' } },
  { label: '2', action: { type: 'digit', digit: '2' } },
  { label: '3', action: { type: 'digit', digit: '3' } },
  { label: '+', action: { type: 'operator', op: '+' }, className: 'op' },
  { label: '±', action: { type: 'negate' }, className: 'fn' },
  { label: '0', action: { type: 'digit', digit: '0' } },
  { label: '.', action: { type: 'dot' } },
  { label: '=', action: { type: 'equals' }, className: 'op' },
];

const Calculator: React.FC = () => {
  const [state, dispatch] = useReducer(reducer, initialState);
  const [pressed, setPressed] = useState<string | null>(null);

  // 键盘支持
  useEffect(() => {
    const handleKey = (e: KeyboardEvent) => {
      let label: string | null = null;

      if (/^[0-9]$/.test(e.key)) {
        dispatch({ type: 'digit', digit: e.key });
        label = e.key;
      } else if (e.key === '.') {
        dispatch({ type: 'dot' });
        label = '.';
      } else if (e.key === '+') {
        dispatch({ type: 'operator', op: '+' });
        label = '+';
      } else if (e.key === '-') {
        dispatch({ type: 'operator', op: '-' });
        label = '−';
      } else if (e.key === '*') {
        dispatch({ type: 'operator', op: '*' });
        label = '×';
      } else if (e.key === '/') {
        e.preventDefault(); // 防止浏览器触发快速查找
        dispatch({ type: 'operator', op: '/' });
        label = '÷';
      } else if (e.key === 'Enter' || e.key === '=') {
        e.preventDefault();
        dispatch({ type: 'equals' });
        label = '=';
      } else if (e.key === 'Backspace') {
        dispatch({ type: 'backspace' });
        label = '⌫';
      } else if (e.key === 'Escape' || e.key.toLowerCase() === 'c') {
        dispatch({ type: 'clear' });
        label = 'C';
      } else if (e.key === '%') {
        dispatch({ type: 'percent' });
        label = '%';
      }

      if (label) {
        setPressed(label);
        window.setTimeout(() => setPressed(null), 120);
      }
    };

    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, []);

  const displaySize =
    state.display.length > 9 ? 'small' : state.display.length > 6 ? 'medium' : 'large';

  return (
    <div className="calculator">
      <div className="screen">
        <div className="expression">{state.expression || '\u00A0'}</div>
        <div className={`display ${displaySize}`}>{state.display}</div>
      </div>
      <div className="keys">
        {keys.map((k) => (
          <button
            key={k.label}
            className={`key ${k.className || ''} ${pressed === k.label ? 'pressed' : ''}`}
            onClick={() => dispatch(k.action)}
          >
            {k.label}
          </button>
        ))}
      </div>
      <div className="hint">键盘：数字 / + − * / ，Enter 求值，Backspace 删除，Esc 清空</div>
    </div>
  );
};

export default Calculator;