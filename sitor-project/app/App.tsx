import React, { useEffect, useReducer } from 'react';
import { createRoot } from 'react-dom/client';
import Calculator from './Calculator.tsx';

const App = () => {
  return (
    <div className="calc-page">
      <Calculator />
    </div>
  );
};

// 挂载：优先使用 #root，不存在则动态创建
let container = document.getElementById('root');
if (!container) {
  container = document.createElement('div');
  container.id = 'root';
  document.body.appendChild(container);
}

createRoot(container).render(<App />);

export default App;
